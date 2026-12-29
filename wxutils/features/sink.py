from pywarpx.LoadThirdParty import load_cupy
from pywarpx import particle_containers, callbacks
from scipy.constants import c as clight
from wxutils.core import CallbackBase
from wxutils.diag.io import OpenPMD  # adjust import path if needed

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
        
        self._keys = (
            "x", "z", "ux", "uy", "uz", "w",
            "nx", "nz",
            "stepScraped", "deltaTimeScraped", "timeScraped",
        )
        self.buffer = {}          # accumulates across steps until clear_buffer() is called
        self.current_step = {}    # overwritten every step

    def _empty_dict(self):
        xp = self.xp
        return {k: xp.array([]) for k in self._keys}

    def clear_buffer(self, species_name=None):
        """Manually clear the accumulated buffer (all species if species_name is None)."""
        if species_name is None:
            self.buffer.clear()
        else:
            self.buffer.pop(species_name, None)

    def get_buffer(self, species_name):
        """Return all scraped particles accumulated since the last clear_buffer()."""
        return self.buffer.get(species_name, self._empty_dict())

    def get_scraped_this_step(self, species_name):
        """Return only the particles scraped during the most recent step."""
        return self.current_step.get(species_name, self._empty_dict())
    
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

        # Reset only the per-step view; self.buffer persists
        self.current_step.clear()

        for name, species_pc in self.species_pcs.items():
            scraped_tiles = {k: [] for k in self._keys}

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
                self.current_step[name] = step_data

                # Append to persistent buffer
                if name in self.buffer and len(self.buffer[name]["x"]) > 0:
                    self.buffer[name] = {
                        k: xp.concatenate([self.buffer[name][k], step_data[k]])
                        for k in self._keys
                    }
                else:
                    self.buffer[name] = {k: v.copy() for k, v in step_data.items()}
            else:
                self.current_step[name] = self._empty_dict()
                
                
    def save(self, species_name=None, use_buffer=True, clear=False):
        """
        Save scraped particles via the OpenPMD IO object.
        - use_buffer=True: writes everything accumulated in self.buffer
        - use_buffer=False: writes only self.current_step
        - clear=True: clears the buffer for the saved species after writing
        """
        warpx = self.sim.extension.warpx
        step = warpx.getistep(self.lev)
        t = warpx.gett_new(self.lev)
        dt = self.sim.time_step_size

        source = self.buffer if use_buffer else self.current_step
        targets = [species_name] if species_name is not None else list(source.keys())

        for name in targets:
            data = source.get(name)
            if not data:
                continue
            self.io.save_particles(name, data, step=step, t=t, dt=dt)

        if use_buffer and clear:
            self.clear_buffer(species_name)

    def close(self):
        """Flush and close the underlying OpenPMD series."""
        if self.io is not None:
            self.io.close()