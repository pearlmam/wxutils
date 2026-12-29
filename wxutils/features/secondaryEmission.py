# -*- coding: utf-8 -*-
# import copy
# import time

import os
from pathlib import Path

import numpy as np
from pywarpx import particle_containers, picmi,callbacks
from pywarpx.LoadThirdParty import load_cupy

from wxutils.ops.physics import energy_to_velocity, apply_angular_dist
from wxutils.features.helpers import set_species_params
# from wxutils.debug import check_array
from wxutils.utils import to_cpu, rng_normal
from wxutils.core import CallbackBase
from wxutils.features.deposit import Deposit
from wxutils.features.sink import ParticleSinkBuffer  # adjust import path if needed   
import wxutils.mpitools as mpit

constants = picmi.constants

saveloc = Path('./diags/hist')
class SecondaryEmission(CallbackBase):
    def __init__(self,species0,sey_method="constant",boundary="eb",**kw):
        self.boundary = boundary
        self.species0 = set_species_params(species0,boundary)
        self.species1 = kw.pop("species1", None)
        self.sey_method = sey_method.lower()
        if self.sey_method == "vaughan":
            self.sey_yield_max = kw.pop("sey_yield_max",None)
            self.sey_energy_max = kw.pop("sey_energy_max",None)
            if self.sey_yield_max is None or self.sey_energy_max is None:
                raise ValueError(
                    "Both 'sey_yield_max' and 'sey_energy_max' must be defined "
                    "when sey_method='vaughan'."
                )
        elif self.sey_method == "constant":
            self.sey_constant = kw.pop("sey_constant",None)
            if self.sey_constant is None:
                raise ValueError(
                    "Parameter 'sey_constant' must be defined "
                    "when sey_method='constant'."
                )

        # Inside SecondaryEmitter.__init__:
        self.sink_buffer = kw.pop("sink_buffer", None)
        if self.sink_buffer is not None and not isinstance(self.sink_buffer, ParticleSinkBuffer):
            raise TypeError(
                f"'sink_buffer' must be a ParticleSinkBuffer instance, "
                f"got {type(self.sink_buffer).__name__}."
            )
        self.sey_energy_thresh = kw.pop("sey_energy_thresh", 5.0)
        self.sec_emit_energy = kw.pop("sec_emit_energy", 5.0)
        self.sigma_energy = kw.pop("sigma_energy", self.sec_emit_energy*.1)
        self.sigma_theta_deg = kw.pop("sigma_theta_deg", 10.0)
        self.relativistic = kw.pop("relativistic", True)
        self.mask = kw.pop("mask",None)
        self.dumprate = kw.pop("dumprate",None)
        self.saveloc = kw.pop("./diags/fields/",None)
        self.rhoSurfName = kw.pop("rhoSurf","rho_surf")
        self.wThresh = kw.pop("wThresh",1e-5)
        self.backend = kw.pop("backend","cupy") # 'cupy' will fallback to numpy if on cpu
        self.dep_method = kw.pop("dep_method",None)
        self.dep_sink = kw.pop("dep_sink",None)
        self.dep_nudge_n = kw.pop("dep_nudge_n",None)
        self.dep_split_spread = kw.pop("dep_split_spread",None)
        self.dep_split_weights = kw.pop("dep_split_weights",[0.25,0.5,0.25])
        self.dep_debug = kw.pop("dep_debug",None)
        self.debug = kw.pop("debug",None)
        
        if self.species1 is None:
            self.species1 = self.species0
        else:
            self.species1 = set_species_params(self.species1)
         
        self.sigma_theta_rad = np.deg2rad(self.sigma_theta_deg)
        self.Uemit = energy_to_velocity(self.sec_emit_energy,self.species1.mass,relativistic=self.relativistic)  # depriciated
        
        self.rank = mpit.get_rank()
        self.lev = 0
        
        
        
    def pre_initialize(self,sim):
        self.sim = sim
        callbacks.installcallback("beforeInitEsolve", self.post_initialize)
        callbacks.installafterstep(self.gen_secondary)
        
        if self.dep_method:
            callbacks.installcallback("afterdeposition",self.add_surface_charge)
            extra_attrs = {"nx":0.0,"nz":0.0}
            self.surface_species0 = picmi.Species(name="surface_species0",
                                            mass = self.species0.mass,
                                            charge = self.species0.charge,
                                            warpx_save_particles_at_eb=False,
                                            warpx_add_real_attributes = extra_attrs,
                                            )
            self.surface_species1 = picmi.Species(name="surface_species1",
                                            mass = self.species1.mass,
                                            charge = -self.species1.charge,
                                            warpx_save_particles_at_eb=False,
                                            warpx_add_real_attributes = extra_attrs,
                                            )
            layout = picmi.PseudoRandomLayout(n_macroparticles_per_cell=1, grid=self.sim.solver.grid)
            sim.add_species(self.surface_species0,layout=layout)
            sim.add_species(self.surface_species1,layout=layout)
            
            self.deposit = Deposit(sim=self.sim,
                                   rho=self.rhoSurfName,
                                   species=[self.surface_species0,self.surface_species1],
                                   method=self.dep_method,
                                   sink=self.dep_sink,
                                   persistent_charge=True,
                                   nudge_n=self.dep_nudge_n,
                                   split_spread=self.dep_split_spread,
                                   split_weights=self.dep_split_weights,
                                   debug = self.dep_debug,
                                   manual_deposit=True,
                                   )
    def post_initialize(self):
        self.xp, _ = load_cupy()
        self.rng = self.xp.random.default_rng()
        if self.sey_method == "vaughan":
            self.sey = NumericalSEY(self.sey_yield_max, self.sey_energy_max, self.sey_energy_thresh, backend=self.backend)
        elif self.sey_method == "constant":
            self.sey = lambda x: np.full_like(x, self.sey_constant)
        self.get_impact_energy = ImpactEnergyCalculator(self.species0.mass, backend=self.backend)
        self.species1_pc = self.sim.particles.get(self.species1.name)

        warpx_buffer = particle_containers.ParticleBoundaryBufferWrapper()
        if self.sink_buffer is not None:
            self.sink_buffer.attach_warpx_buffer(warpx_buffer)
            self.buffer = self.sink_buffer
        else:
            self.buffer = warpx_buffer

        self.bufferVars = ["x", "z", "ux", "uz", "nx", "nz", "w", "deltaTimeScraped"]
        self.setup_diagnostics()
        if self.dumprate is not None and self.saveloc is not None:
            os.makedirs(self.saveloc, exist_ok=True)
            self.dumprate = int(self.dumprate)

        if self.dep_method:
            self.rho = self.sim.fields.get("rho_fp", level=self.lev)
            self.rhoSurf = self.initialize_surface_rho(self.rhoSurfName)
            self.surface_species0_pc = self.sim.particles.get(self.surface_species0.name)
            self.surface_species1_pc = self.sim.particles.get(self.surface_species1.name)
            
    def initialize_surface_rho(self,name="rho_surf"):
        if self.sim.fields.has(name,self.lev):
            return
        rho = self.sim.fields.get('rho_fp',level=self.lev)
        self.rhoSurf = self.sim.fields.alloc_init(name=name,
                            level=self.lev,
                            ba=rho.box_array(),
                            dm=rho.dm(),
                            ncomp=rho.n_comp,
                            ngrow=rho.n_grow_vect,
                            initial_value=0.,
                            redistribute=True,
                            redistribute_on_remake=True,
                            checkpoint_restart=False)
        return self.rhoSurf

    def _gen_secondary(self,x,z,y,ux,uz,uy,nx,nz,ny,w,delta_t):
        eng = self.get_impact_energy(ux,uz)
        nSec = self.sey(eng)
        
        wSec = w*nSec
        I = (wSec>self.wThresh)
        wSec = to_cpu(wSec[I])
        eng_emit = rng_normal(self.rng,self.sec_emit_energy, self.sigma_energy, len(wSec)) # helper needed to use cuda or numpy
        u_emit = energy_to_velocity(eng_emit,self.species1.mass,relativistic=self.relativistic,xp=self.xp)
        uxSec, uzSec = apply_angular_dist(u_emit, nx[I], nz[I], self.sigma_theta_rad, rng=self.rng,xp=self.xp)
        tr = self.sim.time_step_size - delta_t[I]
        xSec = to_cpu(x[I] + tr * uxSec)
        zSec = to_cpu(z[I] + tr * uzSec)
        
        self.species1_pc.add_particles(
            x=xSec,
            z=zSec,
            #y=y[I],
            ux=to_cpu(uxSec),
            uz=to_cpu(uzSec),
            w=wSec,
            unique_particles=True
        )  
        
        if self.dep_method:
            # clear particles first so surface species for that timestep are dumped
            self.surface_species0_pc.clear_particles()
            self.surface_species1_pc.clear_particles()
            # Determine charge
            self.surface_species0_pc.add_particles(x=to_cpu(x),z=to_cpu(z),w=to_cpu(w),nx=to_cpu(nx),nz=to_cpu(nz),unique_particles=True )  
            self.surface_species1_pc.add_particles(x=to_cpu(x[I]),z=to_cpu(z[I]),w=wSec,nx=to_cpu(nx[I]),nz=to_cpu(nz[I]),unique_particles=True)
            self.deposit.deposit_charge()
        
        if self.debug:
            # charge_dep = self.surface_species1_pc.sum_particle_charge(self.lev) + self.surface_species0_pc.sum_particle_charge(self.lev)
            step = self.sim.extension.warpx.getistep(self.lev)
            ranks = 1 if mpit.enabled() else 0 
            angles = self.xp.rad2deg(self.xp.arctan2(uzSec, uxSec))
            ang_mean = angles.mean()
            ang_std = angles.std()
            eng_mean = eng_emit.mean()
            eng_std = eng_emit.std()
            # self.avg_sey.log(nSec.sum(),self.sim.extension.warpx.gett_new(self.lev),count=nSec.size)
            mpit.mpi_print("\n##########  Secondary Emission Debug: Step %i  #######\n"%step)
            if len(x) < 1:
                mpit.mpi_print("No primary particles scraped this step.")
                return
            mpit.mpi_print(f"N Macro Primaries: {len(w)}",ranks=ranks)
            mpit.mpi_print(f"N Macro Secondaries: {len(wSec)}",ranks=ranks)
            mpit.mpi_print(f" N Particles below weight: {len(w)-len(wSec)}")
            mpit.mpi_print(f"Number of Macro Surface Primaries: {self.surface_species0_pc.number_of_particles()}")
            mpit.mpi_print(f"Number of Macro Surface Secondaries: {self.surface_species1_pc.number_of_particles()}")
            mpit.mpi_print(f"x: [{x.min()}, {x.max()}], z: [{z.min()}, {z.max()}]")
            mpit.mpi_print(f"N Secondaries Avg: {nSec.mean()}",ranks=ranks)
            mpit.mpi_print(f"Total weight ratio: {wSec.sum()/w.sum()}")
            # mpit.mpi_print(f"Total Charge Deposited: {charge_dep}",ranks=ranks)
            mpit.mpi_print(f"primary energies: {eng.mean()} +- {eng.std()}",ranks=ranks)
            mpit.mpi_print(f"emission energies: {eng_mean} +- {eng_std}",ranks=ranks)
            mpit.mpi_print(f"emission angles: {ang_mean} +- {ang_std}",ranks=ranks)
            
            mpit.mpi_print(f"Number of Particles: {self.species1_pc.number_of_particles()}")

            # mpit.mpi_print(f"z-position: {z}")
            
            

    def gen_secondary(self):
        name = self.species0.name
        boundary = self.boundary
        x,z,ux,uz,nx,nz,w,delta_t = self.get_buffer_data(name,boundary,variables=self.bufferVars)
        # normal = self.get_boundary_normal()
        # if normal is not None:
        #     # Overwrite the incorrect normals for domain boundaries
        #     nx = np.full_like(x, normal[0])
        #     nz = np.full_like(z, normal[1])
        I = self.mask(x, z) if self.mask is not None else slice(None)
        self._gen_secondary(x[I], z[I], None, ux[I], uz[I], None, nx[I], nz[I], None, w[I], delta_t[I])
        
    def add_surface_charge(self):
        self.rho.saxpy(1.0, self.rhoSurf, 0, 0, 1, 0)
        
    def get_buffer_data(self, species_name, boundary, variables, lev=0):
        return tuple(
            self.concat(self.buffer.get_particle_scraped_this_step(species_name, boundary, var, lev))
            for var in variables
        )
    
    def setup_diagnostics(self):
        if self.debug:
            path = saveloc /Path("avgSEY")
            #self.avg_sey = Diagnostic1D(path,interval=self.dumprate,reduce_op="mean")

    def get_boundary_normal(self):
        # Inward-pointing unit normals for 2D (x, z) or RZ (r, z)
        normals_2d = {
            "x_lo": (1, 0),
            "x_hi": (-1, 0),
            "r_lo": (1, 0),
            "r_hi": (-1, 0),
            "z_lo": (0, 1),
            "z_hi": (0, -1),
        }
    
        # Inward-pointing unit normals for 3D (x, y, z)
        normals_3d = {
            "x_lo": (1, 0, 0),
            "x_hi": (-1, 0, 0),
            "y_lo": (0, 1, 0),
            "y_hi": (0, -1, 0),
            "z_lo": (0, 0, 1),
            "z_hi": (0, 0, -1),
        }
    
        # Adjust this condition to match how your class tracks dimensionality
        # e.g., getattr(self, "dim", 2) == 3 or "y" in self.boundary
        if getattr(self, "dim", 2) == 3:
            normals = normals_3d
        else:
            normals = normals_2d
    
        try:
            return normals.get(self.boundary)
        except KeyError:
            raise ValueError(f"Unknown boundary: {self.boundary!r}")
###### secondary emission models
# NOTE: numba is slower than numpy at this point in the hop funnel
try:
    from numba import njit
    HAS_NUMBA = True
except ImportError:
    HAS_NUMBA = False
    def njit(*args, **kwargs):
        """Dummy decorator if Numba is missing."""
        return lambda fn: fn
  
class NumericalSEY:
    def __init__(self, yield_max,Emax, Eth, backend="auto"):
        """
        Calculates secondary electron emission yield (SEY).
        Binds execution targets during __init__ for zero-branch runtime calls.
        """
        self.xp, _ = load_cupy()
        self.HAS_CUPY = self.xp.__name__ == 'cupy'
        self.Emax = float(Emax)
        self.Eth = float(Eth)
        self.yield_max = yield_max
        # 1. Resolve active engine once during instantiation
        requested = backend.lower()
        if requested == 'auto':
            if self.HAS_CUPY:
                self.backend = 'cupy'
            elif HAS_NUMBA:
                self.backend = 'numba'
            else:
                self.backend = 'numpy'
        else:
            self.backend = requested

        # 2. Bind the runner function handle to the instance
        self._bind_backend()

    def _bind_backend(self):
        # --- GPU PATH (CuPy) ---
        if self.backend == 'cupy' and self.HAS_CUPY:
            cuda_code = f"""
            T xs = (x - (T){self.Eth}) / ((T){self.Emax} - (T){self.Eth});
            if (xs <= (T)0.0) {{
                out = (T)0.0;
            }} else if (xs <= (T)1.0) {{
                out = pow(xs * exp((T)1.0 - xs), (T)0.56);
            }} else if (xs <= (T)3.6) {{
                out = pow(xs * exp((T)1.0 - xs), (T)0.25);
            }} else {{
                out = (T)1.125 / pow(xs, (T)0.35);
            }}
            """
            self._gpu_kernel = self.xp.ElementwiseKernel('T x', 'T out', cuda_code, 'gpu_kernel')
            self._run = self._cupy_run
        elif self.backend == 'numba' and HAS_NUMBA:
            self._run = self._numba_run
        else:
            self._run = self._numpy_run

    # --- Engine Handlers ---
    def _cupy_run(self, x):
        out = self.xp.empty_like(x)
        self._gpu_kernel(x, out)
        return out

    def _numba_run(self, x):
        return self._cpu_kernel(x, self.Emax, self.Eth)

    def _numpy_run(self, x):
        out = np.zeros_like(x, dtype=np.float64)
        xs = (x - self.Eth) / (self.Emax - self.Eth)

        m1 = (xs > 0.0) & (xs <= 1.0)
        m2 = (xs > 1.0) & (xs <= 3.6)
        m3 = xs > 3.6

        x1, x2, x3 = xs[m1], xs[m2], xs[m3]

        out[m1] = (x1 * np.exp(1.0 - x1)) ** 0.56
        out[m2] = (x2 * np.exp(1.0 - x2)) ** 0.25
        out[m3] = 1.125 / (x3 ** 0.35)

        return out

    @staticmethod
    @njit(fastmath=True)
    def _cpu_kernel(x, Emax, Eth):
        out = np.empty_like(x)
        inv_range = 1.0 / (Emax - Eth)

        for i in range(x.shape[0]):
            xs = (x[i] - Eth) * inv_range
            if xs <= 0.0:
                out[i] = 0.0
            elif xs <= 1.0:
                out[i] = (xs * np.exp(1.0 - xs)) ** 0.56
            elif xs <= 3.6:
                out[i] = (xs * np.exp(1.0 - xs)) ** 0.25
            else:
                out[i] = 1.125 / (xs**0.35)

        return out

    def __call__(self, x):
        return self.yield_max*self._run(x)


class ImpactEnergyCalculator:
    def __init__(self, mass, relativistic=True,backend='auto'):
        self.xp, _ = load_cupy()
        self.HAS_CUPY = self.xp.__name__ == 'cupy'
        self.backend = backend
        # Pre-compute physical scalar factors to avoid runtime math overhead
        self.m_over_q = float(mass / constants.q_e)
        self.inv_c_sq = float(1.0 / (constants.c**2))
        self.k_nonrel = float(0.5 * mass / constants.q_e)
        self.relativistic = bool(relativistic)

        # 1. Resolve active engine once during instantiation
        requested = backend.lower()
        if requested == 'auto':
            if self.HAS_CUPY:
                self.backend = 'cupy'
            elif HAS_NUMBA:
                self.backend = 'numba'
            else:
                self.backend = 'numpy'
        else:
            self.backend = requested

        # 2. Bind the exact function references to the instance
        self._bind_backend()

    def _bind_backend(self):
        # --- GPU PATH (CuPy) ---
        if self.backend == 'cupy' and self.HAS_CUPY:
            cuda_2d = f"""
            T u_sq = ux * ux + uz * uz;
            if ({int(self.relativistic)}) {{
                T u_norm_sq = u_sq * (T){self.inv_c_sq};
                out = (T){self.m_over_q} * u_sq / (sqrt((T)1.0 + u_norm_sq) + (T)1.0);
            }} else {{
                out = (T){self.k_nonrel} * u_sq;
            }}
            """
            cuda_3d = f"""
            T u_sq = ux * ux + uy * uy + uz * uz;
            if ({int(self.relativistic)}) {{
                T u_norm_sq = u_sq * (T){self.inv_c_sq};
                out = (T){self.m_over_q} * u_sq / (sqrt((T)1.0 + u_norm_sq) + (T)1.0);
            }} else {{
                out = (T){self.k_nonrel} * u_sq;
            }}
            """
            self._gpu_2d = self.xp.ElementwiseKernel('T ux, T uz', 'T out', cuda_2d, 'impact_energy_2d_gpu')
            self._gpu_3d = self.xp.ElementwiseKernel('T ux, T uy, T uz', 'T out', cuda_3d, 'impact_energy_3d_gpu')

            self._run_2d = self._cupy_2d
            self._run_3d = self._cupy_3d

        elif self.backend == 'numba' and HAS_NUMBA:
            self._run_2d = self._numba_wrapper_2d
            self._run_3d = self._numba_wrapper_3d
        else:
            self._run_2d = self._numpy_2d
            self._run_3d = self._numpy_3d

    # --- CuPy Handlers ---
    def _cupy_2d(self, ux, uz):
        out = self.xp.empty_like(ux)
        self._gpu_2d(ux, uz, out)
        return out

    def _cupy_3d(self, ux, uy, uz):
        out = self.xp.empty_like(ux)
        self._gpu_3d(ux, uy, uz, out)
        return out

    # --- Numba Kernels & Wrappers ---
    @staticmethod
    @njit(fastmath=True)
    def _numba_kernel_2d(ux, uz, m_over_q, inv_c_sq, k_nonrel, relativistic):
        out = np.empty_like(ux)
        for i in range(ux.shape[0]):
            u_sq = ux[i] * ux[i] + uz[i] * uz[i]
            if relativistic:
                u_norm_sq = u_sq * inv_c_sq
                out[i] = m_over_q * u_sq / (np.sqrt(1.0 + u_norm_sq) + 1.0)
            else:
                out[i] = k_nonrel * u_sq
        return out

    @staticmethod
    @njit(fastmath=True)
    def _numba_kernel_3d(ux, uy, uz, m_over_q, inv_c_sq, k_nonrel, relativistic):
        out = np.empty_like(ux)
        for i in range(ux.shape[0]):
            u_sq = ux[i] * ux[i] + uy[i] * uy[i] + uz[i] * uz[i]
            if relativistic:
                u_norm_sq = u_sq * inv_c_sq
                out[i] = m_over_q * u_sq / (np.sqrt(1.0 + u_norm_sq) + 1.0)
            else:
                out[i] = k_nonrel * u_sq
        return out

    def _numba_wrapper_2d(self, ux, uz):
        return self._numba_kernel_2d(ux, uz, self.m_over_q, self.inv_c_sq, self.k_nonrel, self.relativistic)

    def _numba_wrapper_3d(self, ux, uy, uz):
        return self._numba_kernel_3d(ux, uy, uz, self.m_over_q, self.inv_c_sq, self.k_nonrel, self.relativistic)

    # --- Pure NumPy Fallbacks ---
    def _numpy_2d(self, ux, uz):
        u_sq = ux**2 + uz**2
        if self.relativistic:
            u_norm_sq = u_sq * self.inv_c_sq
            return self.m_over_q * u_sq / (np.sqrt(1.0 + u_norm_sq) + 1.0)
        return self.k_nonrel * u_sq

    def _numpy_3d(self, ux, uy, uz):
        u_sq = ux**2 + uy**2 + uz**2
        if self.relativistic:
            u_norm_sq = u_sq * self.inv_c_sq
            return self.m_over_q * u_sq / (np.sqrt(1.0 + u_norm_sq) + 1.0)
        return self.k_nonrel * u_sq

    # --- Clean Runtime Entry Point ---
    def __call__(self, ux, uz, uy=None):
        if uy is None:
            return self._run_2d(ux, uz)
        return self._run_3d(ux, uy, uz)

