from pywarpx.LoadThirdParty import load_cupy
from pywarpx import callbacks
from scipy.constants import c as clight
from wxutils.core import CallbackBase
from wxutils.diag.io import OpenPMD  # adjust import path if needed


class ParticleSinkBuffer:
    """Stores scraped particles from Python ParticleSink instances and
    optionally wraps WarpX's ParticleBoundaryBufferWrapper for unified reads."""

    DEFAULT_KEYS = (
        "x", "z", "ux", "uy", "uz", "w",
        "nx", "nz",
        "stepScraped", "deltaTimeScraped", "timeScraped",
    )

    def __init__(self, warpx_buffer=None, keys=DEFAULT_KEYS):
        self._warpx_buffer = warpx_buffer
        self._keys = tuple(keys)
        self._boundaries = set()   # registered Python sink names
        self._current = {}         # (boundary, lev) -> {species_name: {k: arr}}
        self._buffer = {}          # (boundary, lev) -> {species_name: {k: arr}}
        self._xp = None

    @property
    def keys(self):
        return self._keys

    @property
    def xp(self):
        if self._xp is None:
            self._xp, _ = load_cupy()
        return self._xp

    def register_boundary(self, boundary):
        """Register a Python sink name so lookups never fall through to WarpX."""
        self._boundaries.add(boundary)

    def attach_warpx_buffer(self, warpx_buffer):
        """Attach WarpX's ParticleBoundaryBufferWrapper after WarpX initializes."""
        self._warpx_buffer = warpx_buffer

    # --- Write side (called by ParticleSink.scrape) ---

    def reset_step(self, boundary, lev=0):
        """Clear only this sink's per-step slice; leaves other sinks & cumulative buffer intact."""
        self._current[(boundary, lev)] = {}

    def record(self, boundary, species_name, step_data, lev=0):
        """Store one step's scraped dict for a boundary/species/level."""
        self.register_boundary(boundary)
        xp = self.xp
        key = (boundary, lev)

        self._current.setdefault(key, {})[species_name] = step_data

        buf_map = self._buffer.setdefault(key, {})
        if species_name in buf_map and len(buf_map[species_name]["x"]) > 0:
            buf_map[species_name] = {
                k: xp.concatenate([buf_map[species_name][k], step_data[k]])
                for k in self._keys
            }
        else:
            buf_map[species_name] = {k: v.copy() for k, v in step_data.items()}

    # --- Direct read/clear helpers (used by ParticleSink.save / diagnostics) ---

    def _empty_dict(self):
        return {k: self.xp.array([]) for k in self._keys}

    def get_scraped_this_step(self, species_name, boundary, lev=0):
        return self._current.get((boundary, lev), {}).get(species_name, self._empty_dict())

    def get_buffer(self, species_name, boundary, lev=0):
        return self._buffer.get((boundary, lev), {}).get(species_name, self._empty_dict())

    def get_species_map(self, boundary, lev=0, use_buffer=True):
        """Return {species_name: data_dict} for one sink and level."""
        store = self._buffer if use_buffer else self._current
        return store.get((boundary, lev), {})

    def clear_buffer(self, species_name=None, boundary=None, lev=None):
        """Clear accumulated particles, optionally scoped by boundary, level, or species."""
        for key in list(self._buffer.keys()):
            b, l = key
            if boundary is not None and b != boundary:
                continue
            if lev is not None and l != lev:
                continue
            if species_name is None:
                del self._buffer[key]
            else:
                self._buffer[key].pop(species_name, None)

    # --- WarpX-compatible interface (used by SecondaryEmitter) ---

    def get_particle_scraped_this_step(self, species_name, boundary, var, lev=0):
        if boundary in self._boundaries:
            if var not in self._keys:
                raise KeyError(
                    f"'{var}' not found in ParticleSinkBuffer for '{boundary}'. "
                    f"Available: {list(self._keys)}"
                )
            data = self._current.get((boundary, lev), {}).get(species_name)
            arr = data[var] if data is not None else self.xp.array([])
            # 1-element list matches the sequence shape SecondaryEmitter.concat() expects
            return [arr]

        if self._warpx_buffer is not None:
            print(
                f"[ParticleSinkBuffer] WarpX fallback -> "
                f"species={species_name!r}, boundary={boundary!r}, "
                f"lev={lev}, registered={self._boundaries}",
                flush=True,
            )
            return self._warpx_buffer.get_particle_scraped_this_step(
                species_name, boundary, var, lev
            )

        raise KeyError(
            f"Boundary '{boundary}' is not registered in ParticleSinkBuffer "
            "and no WarpX buffer is attached."
        )

    def __getattr__(self, name):
        warpx_buffer = self.__dict__.get("_warpx_buffer")
        if warpx_buffer is not None:
            return getattr(warpx_buffer, name)
        raise AttributeError(f"'{type(self).__name__}' object has no attribute '{name}'")

class ParticleSink(CallbackBase):
    def __init__(self, name, implicit_function, **kw):
        self.name = name
        self.raw_implicit_function = implicit_function
        self.implicit_function = self._compile_implicit_function(implicit_function)
        self.type = kw.pop("type", None)
        self.species = kw.pop("species", None)
        self.grad_eps = kw.pop("grad_eps", 1e-6)
        self.lev = kw.pop("lev", 0)
        # IO options
        self.io = kw.pop("io", None)
        self.save_path = kw.pop("save_path", f"./diags/{self.name}")
        self.parallel_write = kw.pop("parallel_write", False)

        # Shared buffer (or private one if used standalone)
        self.buffer = kw.pop("buffer", None)
        if self.buffer is None:
            self.buffer = ParticleSinkBuffer()
        self.buffer.register_boundary(self.name)

    def _compile_implicit_function(self, func):
        if callable(func):
            return func
        if not isinstance(func, str):
            raise TypeError(
                f"implicit_function must be a callable or a math expression string, got {type(func).__name__}"
            )

        # Normalize WarpX/C-style operators (e.g. '^' -> '**')
        expr = func.replace("^", "**")

        # Validate: allow Python math via self.xp, plus x and z coordinates
        def compiled(x, z):
            xp = self.xp
            namespace = {
                "x": x,
                "z": z,
                "abs": xp.abs,
                "sqrt": xp.sqrt,
                "sin": xp.sin,
                "cos": xp.cos,
                "tan": xp.tan,
                "exp": xp.exp,
                "log": xp.log,
                "min": xp.minimum,
                "max": xp.maximum,
                "pi": xp.pi,
            }
            return eval(expr, {"__builtins__": {}}, namespace)

        return compiled

    def pre_initialize(self, sim):
        self.sim = sim
        if self.species is None:
            self.species = self.sim.species

        callbacks.installcallback("beforeInitEsolve", self.post_initialize)

    def post_initialize(self):
        self.xp, _ = load_cupy()
        self.species_pcs = {}
        for species in self.species:
            self.species_pcs[species.name] = self.sim.particles.get(species.name)

        if self.io is None:
            self.io = OpenPMD(
                path=self.save_path,
                parallel_write=self.parallel_write,
            )
        self.io.initialize()

        callbacks.installcallback("particlescraper", self.scrape)

    def _compute_normals(self, x, z):
        """Outward 2D unit normal pointing from sink (f > 0) back into domain (f <= 0)."""
        eps = self.grad_eps
        xp = self.xp

        dfdx = (self.implicit_function(x + eps, z) - self.implicit_function(x - eps, z)) / (2.0 * eps)
        dfdz = (self.implicit_function(x, z + eps) - self.implicit_function(x, z - eps)) / (2.0 * eps)

        mag = xp.sqrt(dfdx**2 + dfdz**2)
        mag = xp.where(mag > 0.0, mag, 1.0)

        return -dfdx / mag, -dfdz / mag

    def scrape(self):
        xp = self.xp
        warpx = self.sim.extension.warpx
        step = warpx.getistep(self.lev)
        t_new = warpx.gett_new(self.lev)
        dt = self.sim.time_step_size

        # Reset only this sink's per-step slice
        self.buffer.reset_step(self.name, lev=self.lev)

        for name, species_pc in self.species_pcs.items():
            scraped_tiles = {k: [] for k in self.buffer.keys}

            for pti in species_pc.iterator(self.lev):
                soa = pti.soa()

                # Pure SoA real components in 2D: 0=x, 1=z, 2=w, 3=ux, 4=uy, 5=uz
                x = xp.asarray(soa.get_real_data(0))
                z = xp.asarray(soa.get_real_data(1))
                if len(x) == 0:
                    continue

                w = xp.asarray(soa.get_real_data(2))
                ux = xp.asarray(soa.get_real_data(3))
                uy = xp.asarray(soa.get_real_data(4))
                uz = xp.asarray(soa.get_real_data(5))
                idcpu = xp.asarray(soa.get_idcpu_data())

                f_new = self.implicit_function(x, z)
                hit = f_new > 0.0
                if not xp.any(hit):
                    continue

                xh, zh = x[hit], z[hit]
                uxh, uyh, uzh = ux[hit], uy[hit], uz[hit]
                wh = w[hit]
                f_h = f_new[hit]

                gamma = xp.sqrt(1.0 + (uxh**2 + uyh**2 + uzh**2) / (clight**2))
                vx, vz = uxh / gamma, uzh / gamma

                x_old = xh - vx * dt
                z_old = zh - vz * dt
                f_old = self.implicit_function(x_old, z_old)

                denom = f_h - f_old
                alpha = xp.where(denom != 0.0, f_h / denom, 0.0)
                alpha = xp.clip(alpha, 0.0, 1.0)

                dt_after = alpha * dt
                delta_t_scraped = dt - dt_after
                time_scraped = (t_new - dt) + delta_t_scraped

                x_hit = xh - vx * dt_after
                z_hit = zh - vz * dt_after

                nx, nz = self._compute_normals(x_hit, z_hit)

                # Mark invalid in-place for AMReX/WarpX deletion
                idcpu[hit] = 0

                scraped_tiles["x"].append(x_hit)
                scraped_tiles["z"].append(z_hit)
                scraped_tiles["ux"].append(uxh)
                scraped_tiles["uy"].append(uyh)
                scraped_tiles["uz"].append(uzh)
                scraped_tiles["w"].append(wh)
                scraped_tiles["nx"].append(nx)
                scraped_tiles["nz"].append(nz)
                scraped_tiles["stepScraped"].append(
                    xp.full_like(x_hit, step, dtype=xp.int64)
                )
                scraped_tiles["deltaTimeScraped"].append(delta_t_scraped)
                scraped_tiles["timeScraped"].append(time_scraped)

            if len(scraped_tiles["x"]) > 0:
                step_data = {k: xp.concatenate(v) for k, v in scraped_tiles.items()}
                self.buffer.record(self.name, name, step_data, lev=self.lev)

    def save(self, species_name=None, use_buffer=True, clear=False):
        """
        Save scraped particles via the OpenPMD IO object.
        - use_buffer=True: writes everything accumulated in the buffer
        - use_buffer=False: writes only the current step
        - clear=True: clears the buffer for the saved species after writing
        """
        warpx = self.sim.extension.warpx
        step = warpx.getistep(self.lev)
        t = warpx.gett_new(self.lev)
        dt = self.sim.time_step_size

        source = self.buffer.get_species_map(self.name, self.lev, use_buffer=use_buffer)
        targets = [species_name] if species_name is not None else list(source.keys())

        for name in targets:
            data = source.get(name)
            if not data:
                continue
            self.io.save_particles(name, data, step=step, t=t, dt=dt)

        if use_buffer and clear:
            self.buffer.clear_buffer(
                species_name=species_name, boundary=self.name, lev=self.lev
            )

    def close(self):
        """Flush and close the underlying OpenPMD series."""
        if self.io is not None:
            self.io.close()