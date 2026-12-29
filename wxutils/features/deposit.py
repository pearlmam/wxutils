# -*- coding: utf-8 -*-

from pywarpx import picmi,callbacks
from pywarpx.LoadThirdParty import load_cupy
from wxutils.core import CallbackBase
import wxutils.mpitools as mpit
from wxutils.features.helpers import get_valid_region,set_species_params
from wxutils.features.sink import ParticleSink

_picmi_sink = getattr(picmi, "ParticleSink", None)
VALID_SINK_TYPES = (ParticleSink, _picmi_sink) if _picmi_sink is not None else (ParticleSink,)

class Deposit(CallbackBase):
    """
    deposit = Deposit(rho="rho_electrons",method="warpx",species=electrons)
    """
    
    def __init__(self, **kw):
        self.rhoName = kw.pop("rho", "rho_fp")
        self.method = kw.pop("method", "areaWeighting")
        self.speciesList = kw.pop("species", None)
        self.persistent_charge = kw.pop("persistent_charge", None)
        self.nudge_n = kw.pop("nudge_n", None)
        self.split_spread = kw.pop("split_spread", None)
        self.split_weights = kw.pop("split_weights", [0.25, 0.5, 0.25])
        self.debug = kw.pop("debug", None)
        self.manual_deposit = kw.pop("manual_deposit", False)  # must set up deposit callback manually
    
        # Validate method
        valid_methods = ("warpx","areaWeighting", "surfaceWeighting",
                         "areaWeighting_quad","surface_weighting_quad",
                         "surface_weighting_split"
                         )
        if not isinstance(self.method, str) or self.method not in valid_methods:
            raise ValueError(
                f"Invalid method '{self.method}'. Expected one of: {valid_methods}"
            )
    
        # Validate species
        if self.speciesList is None:
            raise ValueError("'species' is required and cannot be None.")
        elif isinstance(self.speciesList, picmi.Species):
            self.speciesList = [self.speciesList]
        elif isinstance(self.speciesList, (list, tuple)):
            if len(self.speciesList) == 0:
                raise ValueError("'species' cannot be empty.")
            if not all(isinstance(s, picmi.Species) for s in self.speciesList):
                raise TypeError("All items in 'species' must be instances of picmi.Species.")
        else:
            raise TypeError("species must be a picmi.Species or list/tuple of picmi.Species.")
    
        self.speciesList = [set_species_params(s) for s in self.speciesList]
    
        # Validate sink for surfaceWeighting
        self.sinkList = kw.pop("sink", None)
        if self.method == "surfaceWeighting":
            if self.sinkList is None:
                raise ValueError(
                    "'sink' is required when method='surfaceWeighting'."
                )
            elif isinstance(self.sinkList, VALID_SINK_TYPES):
                self.sinkList = [self.sinkList]
            elif isinstance(self.sinkList, (list, tuple)):
                if len(self.sinkList) == 0:
                    raise ValueError("'sink' cannot be empty when method='surfaceWeighting'.")
                if not all(isinstance(s, VALID_SINK_TYPES) for s in self.sinkList):
                    raise TypeError(
                        f"All items in 'sink' must be instances of {VALID_SINK_TYPES}."
                    )
            else:
                raise TypeError(
                    f"sink must be a {VALID_SINK_TYPES} or list/tuple of them."
                )
    
        self.sim = kw.pop("sim", None)
    
        # Catch typos in keyword arguments
        if kw:
            raise TypeError(f"Unexpected keyword argument(s): {', '.join(kw.keys())}")
    
        if self.sim is not None:
            self.pre_initialize(self.sim)
    
        self.lev = 0
        self.exterior = None
        
    def pre_initialize(self,sim):
        callbacks.installcallback("beforeInitEsolve", self.post_initialize)
        self.sim = sim
        if (self.speciesList is None):
            if (self.sim.species is not None):
                self.speciesList = self.sim.species
            else:
                raise TypeError("There are no species to deposit")
        
    def post_initialize(self):
        self.xp, _ = load_cupy()
        self.rho = self.sim.fields.get("rho_fp", level=self.lev)
        self.rho = self._create_scaler_field(self.rhoName, self.rho)
        self._rho = self._initialize_rho_temp()
        self.geom = self.sim.extension.warpx.Geom(self.lev)

        available_species = [s.name for s in self.sim.species]
        self.species_pc = []
        for species in self.speciesList:
            if species.name not in available_species:
                raise ValueError(
                    f"Species '{species.name}' not found in WarpX simulation. "
                    f"Available species: {available_species}"
                )
            self.species_pc.append(self.sim.particles.get(species.name))

        self.pcVars = ["x", "z", "w"]
        self._bind_method()
        if not self.manual_deposit:
            callbacks.installcallback("afterdeposition", self.deposit_charge)
        
        if self.debug:
            callbacks.installcallback("afterstep", self._compare_rho_after_step)
            
    def _initialize_rho_temp(self):
        '''
        Temp rho field might be needed to sum and fill boundaries.
        '''
        if self.persistent_charge:
            self._rhoName = f"_{self.rhoName}"
            self._rho = self._create_scaler_field(self._rhoName,self.rho)
        else:
            self._rho = self.rho
        return self._rho
    
    def _initialize_exterior_mask(self):
        '''
        This creates a field where values >0 are outside vacuum.
        
        Because sdf and rho fields can have different number of guards, 
        the exterior field updates at valid locations and fills the boundary after.
        '''
        self.exterior = self._create_scaler_field(f"exterior_for_{self.rhoName}", self.rho)
        ng_ext = self.exterior.n_grow_vect
        for ext_arr in self.exterior.to_xp():
            ext_arr.fill(0.0)

        lev_info = self.get_lev_info(self.lev)
        dx, dz = lev_info.dxyz
        xmin, zmin = self.sim.solver.grid.lower_bound

        # self.exterior matches self.rho (nodal, consistent with _surface_weighting)
        off_x = 0.0
        off_z = 0.0
        xp = self.xp
        for sink in self.sinkList:
            if isinstance(sink, ParticleSink):
                for mfi in self.exterior:
                    ext_arr = self.exterior.array(mfi).to_xp()
                    ext_valid = get_valid_region(ext_arr, ng_ext)

                    bx = mfi.validbox()
                    lo = bx.small_end
                    hi = bx.big_end

                    x_1d = xmin + (xp.arange(lo[0], hi[0] + 1) + off_x) * dx
                    z_1d = zmin + (xp.arange(lo[1], hi[1] + 1) + off_z) * dz
                    X, Z = xp.meshgrid(x_1d, z_1d, indexing="ij")

                    mask = (sink.implicit_function(X, Z) >= 0.0).astype(ext_valid.dtype)
                    while mask.ndim < ext_valid.ndim:
                        mask = mask[..., None]
                    ext_valid += mask
            else:
                fieldName = "distance_to_" + sink.name
                sdf = self.sim.fields.get(fieldName, level=self.lev)
                ng_sdf = sdf.n_grow_vect
                for mfi in self.exterior:
                    ext_arr = self.exterior.array(mfi).to_xp()
                    sdf_arr = sdf.array(mfi).to_xp()
                    ext_valid = get_valid_region(ext_arr, ng_ext)
                    sdf_valid = get_valid_region(sdf_arr, ng_sdf)
                    ext_valid += (sdf_valid >= 0.0).astype(ext_valid.dtype)

        self.exterior.fill_boundary()
    
    def _bind_method(self):
        if (("Quad" in self.method) and 
           ("Split" in self.method) and 
           (min(self.rho.n_grow_vect) < 2)):
            raise Exception(f"Method '{self.method}' requires Field '{self.rhoName}' to have >= 2 guard cells, set n_grow >= 2")
        
        # if ("surface" in self.method) and (self.nudge_n or self.split_spread):
        #     if max(self.nudge_n,self.split_spread) > min(self.rho.n_grow_vect):
        #         raise Exception(f"Method '{self.method}' requires Field {self.rhoName} to have >= max(nudge_n,split_spread) guard cells")
        
            
            for species_pc in self.species_pc:
                if (("nx" not in species_pc.real_soa_names) and 
                    ("nz" not in species_pc.real_soa_names) and
                    (self.nudge_n or self.split_spread)):
                    raise Exception(f"With 'nudge_n' or 'split_spread' defined, method '{self.method}' requires Species '{species_pc}' to have 'nx' and 'nz' attributes that describe the normal of the surface.")
        valid_methods = ["areaWeighting","areaWeightingQuad","surfaceWeighting","surfaceWeightingQuad","warpx"]
        if self.method == "areaWeighting":
            self._deposit_charge = self.area_weighting
        elif self.method == "areaWeightingQuad":
            self._deposit_charge = self.area_weighting_quad
        elif self.method == "surfaceWeighting":
            self._deposit_charge = self.surface_weighting
            self._initialize_exterior_mask()  
        elif self.method == "surfaceWeightingQuad":
            self._deposit_charge = self.surface_weighting_quad
            self._initialize_exterior_mask()  
        elif self.method == "warpx":
            self._deposit_charge = self.warpx_deposit_charge
        else:
            raise Exception(f"Method '{self.method}' must be one of {valid_methods}")
    
    def deposit_charge(self):
        self._rho.set_val(0.0)
        self._deposit_charge()

        periodicity = self.geom.periodicity()
        self._rho.sum_boundary(periodicity)

        # Zero Dirichlet wall nodes BEFORE filtering so x=1 doesn't pull in wall charge
        self.apply_boundary_conditions(self._rho)

        if self.sim.use_filter:
            self.apply_bilinear_filter(self._rho, npass_each_dir=[1, 1])
            # Re-zero Dirichlet wall nodes AFTER filtering (filter smears 0.25*phi[1] onto x=0)
            self.apply_boundary_conditions(self._rho)

        if self.persistent_charge:
            self.rho.saxpy(1.0, self._rho, 0, 0, 1, 0)

    def _apply_3pt_filter_pass(self, mf, axis, alpha, stride=1):
        """Apply WarpX 3-point filter:
        phi_f[j] = alpha * phi[j] + 0.5 * (1 - alpha) * (phi[j - s] + phi[j + s])
        """
        periodicity = self.geom.periodicity()
        ng = mf.n_grow_vect
        ndim = len(self.geom.domain.small_end)

        assert ng[axis] >= stride, (
            f"Need at least {stride} guard cell(s) along axis {axis}, got {ng[axis]}"
        )

        # Snapshot all tiles before writing (avoids read-after-write mixing)
        snapshots = [mf.array(mfi).to_xp().copy() for mfi in mf]
        w_side = 0.5 * (1.0 - alpha)

        for mfi, src in zip(mf, snapshots):
            dst = mf.array(mfi).to_xp()
            s_dst = [slice(ng[k], -ng[k] if ng[k] > 0 else None) for k in range(ndim)]
            s_c = list(s_dst)
            s_m = list(s_dst)
            s_p = list(s_dst)

            s_m[axis] = slice(
                ng[axis] - stride,
                (-ng[axis] - stride) if ng[axis] > 0 else -stride,
            )
            s_p[axis] = slice(
                ng[axis] + stride,
                (-ng[axis] + stride) if ng[axis] > stride else None,
            )

            dst[tuple(s_dst)] = (
                alpha * src[tuple(s_c)]
                + w_side * (src[tuple(s_m)] + src[tuple(s_p)])
            )

        mf.fill_boundary(periodicity)

    def apply_bilinear_filter(self, mf=None, npass_each_dir=None, compensation=False, strides=(1,)):
        """Apply WarpX's separable bilinear filter with optional stride & compensation."""
        if mf is None:
            mf = self._rho

        periodicity = self.geom.periodicity()
        ndim = len(self.geom.domain.small_end)
        if npass_each_dir is None:
            npass_each_dir = [1] * ndim

        mf.fill_boundary(periodicity)

        for stride in strides:
            for d in range(ndim):
                n = npass_each_dir[d]
                if n <= 0:
                    continue

                # n bilinear passes (alpha = 0.5)
                for _ in range(n):
                    self._apply_3pt_filter_pass(mf, axis=d, alpha=0.5, stride=stride)

                # Optional compensation pass: alpha_c = n / 2 + 1
                if compensation:
                    alpha_c = 0.5 * n + 1.0
                    self._apply_3pt_filter_pass(mf, axis=d, alpha=alpha_c, stride=stride)

    def apply_boundary_conditions(self, mf=None):
        """Zero physical non-periodic boundary nodes and fill guard cells."""
        if mf is None:
            mf = self._rho

        periodicity = self.geom.periodicity()
        domain = self.geom.domain
        ng = mf.n_grow_vect
        ndim = len(domain.small_end)

        is_periodic = [
            periodicity.is_periodic(d)
            if hasattr(periodicity, "is_periodic")
            else periodicity.period[d] > 0
            for d in range(ndim)
        ]

        if not all(is_periodic):
            for mfi in mf:
                bx = mfi.validbox()
                arr = mf.array(mfi).to_xp()
                for d in range(ndim):
                    if is_periodic[d]:
                        continue

                    lo_d = domain.small_end[d]
                    hi_d = domain.big_end[d] + 1  # nodal upper bound

                    idx_lo = [slice(None)] * arr.ndim
                    idx_hi = [slice(None)] * arr.ndim
                    idx_lo[d] = ng[d]
                    idx_hi[d] = -ng[d] - 1 if ng[d] > 0 else -1

                    if bx.small_end[d] == lo_d:
                        arr[tuple(idx_lo)] = 0.0
                    if bx.big_end[d] == hi_d:
                        arr[tuple(idx_hi)] = 0.0

        mf.fill_boundary(periodicity)

    def warpx_deposit_charge(self,):
        #mpit.mpi_print(f"shape: {self.rho.shape}",ranks="all")
        for species_pc in self.species_pc:
            species_pc.deposit_charge(self._rho,lev=self.lev)
            
    def area_weighting(self,):
        for species,species_pc in zip(self.speciesList,self.species_pc):
            q = species.charge
            for pti in species_pc.iterator(level=self.lev):
                rho_arr = self._rho.array(pti).to_xp()
                self._area_weighting(pti,rho_arr, q, self.lev)
    
    def area_weighting_quad(self,):
        for species,species_pc in zip(self.speciesList,self.species_pc):
            q = species.charge
            for pti in species_pc.iterator(level=self.lev):
                rho_arr = self._rho.array(pti).to_xp()
                self._area_weighting_quad(pti,rho_arr, q, self.lev)
                
    def surface_weighting(self,):
        for species,species_pc in zip(self.speciesList,self.species_pc):
            q = species.charge
            for pti in species_pc.iterator(level=self.lev):
                rho_arr = self._rho.array(pti).to_xp()
                ext_arr = self.exterior.array(pti).to_xp()
                self._surface_weighting(pti,rho_arr,ext_arr, q, self.lev)
                
    def surface_weighting_quad(self,):
        for species,species_pc in zip(self.speciesList,self.species_pc):
            q = species.charge
            for pti in species_pc.iterator(level=self.lev):
                rho_arr = self._rho.array(pti).to_xp()
                ext_arr = self.exterior.array(pti).to_xp()
                self._surface_weighting_quad(pti,rho_arr,ext_arr, q, self.lev)
    
    def surface_weighting_split(self,):
        for species,species_pc in zip(self.speciesList,self.species_pc):
            q = species.charge
            for pti in species_pc.iterator(level=self.lev):
                rho_arr = self._rho.array(pti).to_xp()
                ext_arr = self.exterior.array(pti).to_xp()
                self._surface_weighting_split(pti,rho_arr,ext_arr, q, self.lev)
    

    def _area_weighting(self,pti,rho_arr,q,lev=0):
        """
        Deposits charge onto a 2D numpy grid 'rho' [nx, nz].
        """
        x, z, w = pti["x"], pti["z"], pti["w"]
        if len(x) == 0:
            return
        # mpit.mpi_print(f"pti index {pti.index}: min max:{min(z):.5} {max(z):.5}","all")
        lev_info = self.get_lev_info(lev)
        dx,dz = lev_info.dxyz
        xmin, zmin = self.sim.solver.grid.lower_bound
        ng_x = self._rho.n_grow_vect[0]
        ng_z = self._rho.n_grow_vect[1]

        # Get the global cell index offset for this specific grid box
        fab_lo = pti.validbox().small_end
        fab_lo_x, fab_lo_z = fab_lo[0], fab_lo[1]
        
        #mpit.mpi_print(f"pti index {pti.index}: rho shape {rho_arr.shape}","all")
        #mpit.mpi_print(f"pti index {pti.index}: lo_z {fab_lo_z}","all")
        # mpit.mpi_print(f"pti index {pti.index}: ng_z {ng_z}","all")
        # Convert particle positions to local array indices (accounting for offset + ghost cells)
        x_cell = (x - xmin) / dx - fab_lo_x + ng_x
        z_cell = (z - zmin) / dz - fab_lo_z + ng_z

        i = self.xp.floor(x_cell).astype(int)
        j = self.xp.floor(z_cell).astype(int)
        fx, fz = x_cell - i, z_cell - j
        cell_area = dx * dz
        q_eff = (q * w) / cell_area

        w00 = (1.0 - fx) * (1.0 - fz) * q_eff
        w10 = fx * (1.0 - fz) * q_eff
        w01 = (1.0 - fx) * fz * q_eff
        w11 = fx * fz * q_eff

        # Slice 4D array (nx, nz, 1, 1) down to 2D
        fab_view = rho_arr[:, :, 0, 0] if rho_arr.ndim == 4 else rho_arr
        
        # Accumulate into local FAB array
        self.xp.add.at(fab_view, (i, j), w00)
        self.xp.add.at(fab_view, (i + 1, j), w10)
        self.xp.add.at(fab_view, (i, j + 1), w01)
        self.xp.add.at(fab_view, (i + 1, j + 1), w11)
        if self.debug:
            dep_weights=[w00,w01,w10,w11]
            self._debug_weights(weights=w,dep_weights=dep_weights,valid=None, q=q, lev=lev)
    
    def _area_weighting_quad(self, pti, rho_arr, q, lev=0):
        """
        Un-validated and has some for-loops that can be vectorized
        Deposits charge onto a 2D grid 'rho' [nx, nz] using 2nd-order (TSC / Quadratic Spline) area weighting.
        Requires self._rho to have at least n_grow_vect >= 2.
        
        This effectively moves the charge to the nearest grid point, and deposits charge on a 9-node stencil
        """
        x, z, w = pti["x"], pti["z"], pti["w"]
        if len(x) == 0:
            return
    
        lev_info = self.get_lev_info(lev)
        dx,dz = lev_info.dxyz
        xmin, zmin = self.sim.solver.grid.lower_bound
        ng_x = self._rho.n_grow_vect[0]
        ng_z = self._rho.n_grow_vect[1]
    
        # Get local patch offset
        fab_lo = pti.validbox().small_end
        fab_lo_x, fab_lo_z = fab_lo[0], fab_lo[1]
    
        # Continuous cell coordinates
        x_cell = (x - xmin) / dx - fab_lo_x + ng_x
        z_cell = (z - zmin) / dz - fab_lo_z + ng_z
    
        # Nearest Grid Point (NGP) indices
        i = self.xp.floor(x_cell + 0.5).astype(int)
        j = self.xp.floor(z_cell + 0.5).astype(int)
    
        # Fractional offsets from NGP: dx_p, dz_p in [-0.5, 0.5]
        dx_p = x_cell - i
        dz_p = z_cell - j
    
        cell_area = dx * dz
        q_eff = (q * w) / cell_area
    
        # 1D Quadratic B-spline weights for offset nodes (-1, 0, +1)
        sx_m1 = 0.5 * (0.5 - dx_p)**2
        sx_0  = 0.75 - dx_p**2
        sx_p1 = 0.5 * (0.5 + dx_p)**2
    
        sz_m1 = 0.5 * (0.5 - dz_p)**2
        sz_0  = 0.75 - dz_p**2
        sz_p1 = 0.5 * (0.5 + dz_p)**2
    
        sx = [sx_m1, sx_0, sx_p1]
        sz = [sz_m1, sz_0, sz_p1]
    
        # Slice 4D array down to 2D
        fab_view = rho_arr[:, :, 0, 0] if rho_arr.ndim == 4 else rho_arr
    
        # Deposit across 3x3 stencil
        for di_idx, di in enumerate([-1, 0, 1]):
            for dj_idx, dj in enumerate([-1, 0, 1]):
                weight = sx[di_idx] * sz[dj_idx] * q_eff
                self.xp.add.at(fab_view, (i + di, j + dj), weight)
        
        # if self.debug:
        #     dep_weights=[w00,w01,w10,w11]
        #     self._debug_weights(weights=w,dep_weights=dep_weights,valid=valid, q=q, lev=lev)
    
    
    def _surface_weighting(self,pti,rho_arr,ext_arr,q,lev=0):
        """
        Deposits charge exclusively into dielectric nodes.
        - nx, ny: Normal unit vectors pointing INTO the dielectric.
        - is_dielectric: 2D boolean mask (True = Dielectric, False = Vacuum).
        """
        x, z, w = pti["x"], pti["z"], pti["w"]
        if len(x) == 0:
            return
        lev_info = self.get_lev_info(lev)
        dx,dz = lev_info.dxyz
        xmin, zmin = self.sim.solver.grid.lower_bound
        
        # Nudge scraped particle positions slightly into dielectric along surface normal
        if self.nudge_n or self.split_spread:
            nx, nz = -pti["nx"], -pti["nz"]
            x, z, w = self._nudge_split_particles(x, z, w, nx, nz, self.nudge_n, self.split_spread,self.split_weights)
        ng_x = self._rho.n_grow_vect[0]
        ng_z = self._rho.n_grow_vect[1]

        # Get the global cell index offset for this specific grid box
        fab_lo = pti.validbox().small_end
        fab_lo_x, fab_lo_z = fab_lo[0], fab_lo[1]
        
        # Convert particle positions to local array indices (accounting for offset + ghost cells)
        x_cell = (x - xmin) / dx - fab_lo_x + ng_x
        z_cell = (z - zmin) / dz - fab_lo_z + ng_z

        i = self.xp.floor(x_cell).astype(int)
        j = self.xp.floor(z_cell).astype(int)

        fx, fz = x_cell - i, z_cell - j
        
        # Standard bilinear shape factors
        s00 = (1.0 - fx) * (1.0 - fz)
        s10 = fx * (1.0 - fz)
        s01 = (1.0 - fx) * fz
        s11 = fx * fz
        
        # Dielectric mask at corner nodes
        ext_view = ext_arr.squeeze()
        m00 = ext_view[i, j].astype(float)
        m10 = ext_view[i + 1, j].astype(float)
        m01 = ext_view[i, j + 1].astype(float)
        m11 = ext_view[i + 1, j + 1].astype(float)
    
        # Apply mask and compute normalization denominator
        w00 = s00 * m00
        w10 = s10 * m10
        w01 = s01 * m01
        w11 = s11 * m11
        
        w_tot = w00 + w10 + w01 + w11
        # mpit.mpi_print("AFTER weight mask apply: surface_weighting()")
        
        cell_area = dx * dz
        q_eff = (q * w) / cell_area
        
        # Safe division: zero out weights where no dielectric node is in stencil
        valid = w_tot > 0

        w_tot_safe = self.xp.where(valid, w_tot, 1.0)

        w00 = self.xp.where(valid, (w00 / w_tot_safe) * q_eff, 0.0)
        w10 = self.xp.where(valid, (w10 / w_tot_safe) * q_eff, 0.0)
        w01 = self.xp.where(valid, (w01 / w_tot_safe) * q_eff, 0.0)
        w11 = self.xp.where(valid, (w11 / w_tot_safe) * q_eff, 0.0)
        
        # Slice 4D array (nx, nz, 1, 1) down to 2D
        fab_view = rho_arr.squeeze()
        # Deposit into dielectric nodes
        self.xp.add.at(fab_view, (i, j), w00)
        self.xp.add.at(fab_view, (i + 1, j), w10)
        self.xp.add.at(fab_view, (i, j + 1), w01)
        self.xp.add.at(fab_view, (i + 1, j + 1), w11)
        
        ## old debug code
        # s00 = s00 * q * w / cell_area
        # s10 = s10 * q * w / cell_area
        # s01 = s01 * q * w / cell_area
        # s11 = s11 * q * w / cell_area
        # mpit.mpi_print("s00, s10, s01, s11 = %.2e, %.2e, %.2e, %.2e,"%(s00.sum(),s10.sum(),s01.sum(),s11.sum()))
        # mpit.mpi_print("w00, w10, w01, w11 = %.2e, %.2e, %.2e, %.2e,"%(w00.sum(),w10.sum(),w01.sum(),w11.sum()))
        if self.debug:
            dep_weights=[w00,w01,w10,w11]
            self._debug_weights(weights=w,dep_weights=dep_weights,valid=valid, q=q, lev=lev)
          
    def _surface_weighting_quad(self, pti, rho_arr, ext_arr, q, lev=0):
        """
        Un-validated and has some for-loops that can be vectorized
        Deposits charge exclusively into dielectric nodes using 2nd-order (TSC) weighting.
        Requires self._rho and ext_arr to have at least n_grow_vect >= 2.
        """
        x, z, w = pti["x"], pti["z"], pti["w"]
        if len(x) == 0:
            return
            
        lev_info = self.get_lev_info(lev)
        dx,dz = lev_info.dxyz
        xmin, zmin = self.sim.solver.grid.lower_bound
        
        # Nudge scraped particle positions into dielectric along surface normal
        # Nudge scraped particle positions slightly into dielectric along surface normal
        if self.nudge_n or self.split_spread:
            nx, nz = -pti["nx"], -pti["nz"]
            x, z, w = self._nudge_split_particles(x, z, w, nx, nz, self.nudge_n, self.split_spread,self.split_weights)
        
    
        ng_x = self._rho.n_grow_vect[0]
        ng_z = self._rho.n_grow_vect[1]
    
        # Get local patch offset
        fab_lo = pti.validbox().small_end
        fab_lo_x, fab_lo_z = fab_lo[0], fab_lo[1]
        
        # Continuous local cell coordinates
        x_cell = (x - xmin) / dx - fab_lo_x + ng_x
        z_cell = (z - zmin) / dz - fab_lo_z + ng_z
    
        # Nearest Grid Point (NGP) indices
        i = self.xp.floor(x_cell + 0.5).astype(int)
        j = self.xp.floor(z_cell + 0.5).astype(int)
    
        # Fractional offsets from NGP in [-0.5, 0.5]
        dx_p = x_cell - i
        dz_p = z_cell - j
    
        # 1D Quadratic B-spline weights for relative nodes (-1, 0, +1)
        sx_m1 = 0.5 * (0.5 - dx_p)**2
        sx_0  = 0.75 - dx_p**2
        sx_p1 = 0.5 * (0.5 + dx_p)**2
    
        sz_m1 = 0.5 * (0.5 - dz_p)**2
        sz_0  = 0.75 - dz_p**2
        sz_p1 = 0.5 * (0.5 + dz_p)**2
    
        sx = [sx_m1, sx_0, sx_p1]
        sz = [sz_m1, sz_0, sz_p1]
    
        # Views squeezed down to 2D
        ext_view = ext_arr.squeeze()
        fab_view = rho_arr.squeeze()
    
        # Step 1: Compute masked shape factors and sum denominator over 3x3 stencil
        w_masked = {}
        w_tot = self.xp.zeros_like(x, dtype=float)
    
        for di_idx, di in enumerate([-1, 0, 1]):
            for dj_idx, dj in enumerate([-1, 0, 1]):
                s_factor = sx[di_idx] * sz[dj_idx]
                mask = ext_view[i + di, j + dj].astype(float)
                
                node_w = s_factor * mask
                w_masked[(di, dj)] = node_w
                w_tot += node_w

        # Step 2: Renormalize weights to conserve charge across valid nodes
        cell_area = dx * dz
        q_eff = (q * w) / cell_area
    
        valid = w_tot > 0
        w_tot_safe = self.xp.where(valid, w_tot, 1.0)
    
        # Step 3: Deposit into grid
        for (di, dj), node_w in w_masked.items():
            w_final = self.xp.where(valid, (node_w / w_tot_safe) * q_eff, 0.0)
            self.xp.add.at(fab_view, (i + di, j + dj), w_final)
        
        # if self.debug:
        #     dep_weights=[w00,w01,w10,w11]
        #     self._debug_weights(weights=w,dep_weights=dep_weights,valid=valid, q=q, lev=lev)

    def _nudge_split_particles(self, x, z, w, nx, nz, nudge_n=None, spread_t=None,split_weights=[0.25,0.50,0.25],lev=0):
        """
        Expands N particles into 3N sub-particles smoothed tangentially along the surface.
        - nudge_n: Normal inward displacement fraction (relative to cell size).
        - spread_t: Tangential spread distance fraction (e.g., 0.5 = half cell size).
        """
        lev_info = self.get_lev_info(lev)
        min_dx = min(lev_info.dxyz)
        if self.debug: 
            w_tot_0 = w.sum()
            num_particles_0 = w.size
        if nudge_n:
            d_n = nudge_n * min_dx
            x = x + d_n * nx
            z = z + d_n * nz
        if spread_t:
            d_t = spread_t * min_dx
            # Inward normal and surface tangent vectors
            # (nx, nz are already negated inward normals from pti)
            tx, tz = -nz, nx
    
            # 3-Point Binomial weights: 25% left, 50% center, 25% right
            x_left   = x - d_t * tx
            z_left   = z - d_t * tz
            w_left   = split_weights[0] * w
        
            x_center = x
            z_center = z
            w_center = split_weights[1] * w
        
            x_right  = x + d_t * tx
            z_right  = z + d_t * tz
            w_right  = split_weights[2] * w
        
            # Concatenate into 3N sub-particle arrays
            x = self.concat([x_left, x_center, x_right])
            z = self.concat([z_left, z_center, z_right])
            w = self.concat([w_left, w_center, w_right])
            
        if self.debug:
            nsteps = 1000000
            step = self.sim.extension.warpx.getistep(self.lev)
            tol = 1e-5
            w_tot_1 = w.sum()
            num_particles_1 = w.size
            w_ratio = w_tot_1 / w_tot_0 
            n_ratio = num_particles_1 / num_particles_0
            string = "##########  Deposition Split Particles Debug: Step %i  #######\n"%step
            string += f"w_out/w_in = {w_ratio:0.3f}\n"
            string += f"n_out/n_in = {n_ratio:0.3f}\n"
            if (abs(n_ratio-3.0)>tol) or (abs(w_ratio-1.0)>tol) or step%nsteps==0:
                mpit.mpi_print(string,ranks=-1)
        
        return x,z,w

    def _debug_weights(self,weights=None,dep_weights=None,valid=None, q=None, lev=0):
        if self.debug:
            nsteps = 1000000
            step = self.sim.extension.warpx.getistep(lev)
            # only print if particles lost and every n steps
            string = "##########  Deposition Weight Continuity Debug: Step %i  #######\n"%step
            # mpit.mpi_print("##########  Step %i  #######"%self.sim.extension.warpx.getistep(lev))
            num_lost = 0
            Qratio = 1.00
            tol = 1e-5
            if valid is not None:
                num_lost = len(valid) - valid.sum()
                string += "Lost Particles = %i\n"%(num_lost)
                #mpit.mpi_print("Lost Particles = %i"%(num_lost))
            if (weights is not None) and (dep_weights is not None) and q:
                lev_info = self.get_lev_info(lev)
                dx,dz = lev_info.dxyz
                cell_area = self.xp.prod(self.xp.array(self.xp.array([dx,dz])))
                q_eff = q  / cell_area
                Qin = weights.sum() * q_eff
                Qout = self.xp.array([w.sum() for w in dep_weights]).sum() 
                Qratio = Qout/Qin
                string += "Qout/Qin = %.10f\n"%(Qratio)
                # mpit.mpi_print("Qout/Qin = %.3f"%(Qout/Qin))
            if num_lost > 0 or (abs(Qratio-1.0)>tol) or step%nsteps==0:
                mpit.mpi_print(string,ranks=-1)

        
    def get_pc_data(self, species_pc, variables, lev=0):
        data_arrays = species_pc.get_particle_real_arrays('x', lev)
        return tuple(self.concat(data_arrays) for var in variables)
    
    def _create_scaler_field(self,name,refField,exist_ok=True):
        if self.sim.fields.has(name,self.lev):
            if exist_ok:
                return self.sim.fields.get(name,level=refField.level)
            else:
                raise Exception("Field '{name}' already exists and 'exist_ok' is False")
        
        return self.sim.fields.alloc_init(name=name,
                            level=refField.level,
                            ba=refField.box_array(),
                            dm=refField.dm(),
                            ncomp=refField.n_comp,
                            ngrow=refField.n_grow_vect,
                            initial_value=0.,
                            redistribute=True,
                            redistribute_on_remake=True,
                            checkpoint_restart=False)
    
    
    ####################################################
    #         Debug helpers
    ####################################################
    def _report_diff(self, tag, mine_v, theirs_v):
         diff = self.xp.abs(mine_v - theirs_v)
         diff_int = diff[2:-2, 2:-2]
         max_idx = self.xp.unravel_index(self.xp.argmax(diff), diff.shape)
         print(
             f"  [{tag}] shape={tuple(mine_v.shape)} "
             f"max|diff|={float(self.xp.max(diff)):.6e} @ {tuple(int(i) for i in max_idx)} | "
             f"int_max|diff|={float(self.xp.max(diff_int)):.6e} | "
             f"max|m|={float(self.xp.max(self.xp.abs(mine_v))):.6e}, "
             f"max|t|={float(self.xp.max(self.xp.abs(theirs_v))):.6e} | "
             f"sum_m={float(self.xp.sum(mine_v)):.6e}, "
             f"sum_t={float(self.xp.sum(theirs_v)):.6e}",
             flush=True,
             )
 
    def _compare_rho(self, tag):
        warpx_rho_mf = self.sim.fields.get("rho_fp", level=self.lev)
        ng_m = self._rho.n_grow_vect
        ng_t = warpx_rho_mf.n_grow_vect
        sm_x = slice(ng_m[0], -ng_m[0]) if ng_m[0] > 0 else slice(None)
        sm_z = slice(ng_m[1], -ng_m[1]) if ng_m[1] > 0 else slice(None)
        st_x = slice(ng_t[0], -ng_t[0]) if ng_t[0] > 0 else slice(None)
        st_z = slice(ng_t[1], -ng_t[1]) if ng_t[1] > 0 else slice(None)

        for mfi in self._rho:
            m_v = self._rho.array(mfi).to_xp()[sm_x, sm_z, 0, 0]
            t_v = warpx_rho_mf.array(mfi).to_xp()[st_x, st_z, 0, 0]
            self._report_diff(f"{tag} t{mfi.index}", m_v, t_v)
            diff = self.xp.abs(m_v - t_v)
            print(
                f"  [edges t{mfi.index}] "
                f"left(i=0)={float(self.xp.max(diff[0, :])):.3e}, "
                f"right(i=-1)={float(self.xp.max(diff[-1, :])):.3e}, "
                f"bot(j=0)={float(self.xp.max(diff[:, 0])):.3e}, "
                f"top(j=-1)={float(self.xp.max(diff[:, -1])):.3e}, "
                f"int={float(self.xp.max(diff[1:-1, 1:-1])):.3e}",
                flush=True,
            )
            
            # Inside _compare_rho_after_step (nodal arrays, before any diagnostic averaging)
            if mfi.index == 0:
                print("nodal x=0 mine:  ", m_v[0, :5])
                print("nodal x=0 theirs:", t_v[0, :5])
                print("nodal x=0 ratio: ", t_v[0, :5] / m_v[0, :5])
            elif mfi.index == 1:
                print("nodal x=-1 mine:  ", m_v[-1, :5])
                print("nodal x=-1 theirs:", t_v[-1, :5])
                print("nodal x=-1 ratio: ", t_v[-1, :5] / m_v[-1, :5])
 
    def _compare_rho_after_step(self):
        self._compare_rho("afterstep")
        
    
        