#!/usr/bin/env python3
#%matplotlib qt

import argparse

import numpy as np
from pywarpx import picmi

from wxutils.features.secondaryEmission import SecondaryEmission
from wxutils.ops.physics import energy_to_velocity
from wxutils.ops.calc import flux_from_current
from wxutils.diag.insitu import InSituMPL,InSituParticles
from wxutils.diag import hist,io,field
# from wxutils.diag.field import Diagnostic2D
from wxutils.utils import delete_diagnostics,save_pywarpx_inputs
from wxutils.features.sink import ParticleSink

import wxutils.memory as memory
constants = picmi.constants

## parse inputs
parser = argparse.ArgumentParser(
        description="Run custom charge deposition parity test."
    )
parser.add_argument(
        "--dep-method",
        type=str,
        default="warpx",
        help="Deposit method for wxutils deposit",
    )
parser.add_argument(
        "--use-filter",
        type=int,
        default=0,
        choices=[0, 1],
        help="Enable WarpX bilinear filter (0 or 1).",
    )

args = parser.parse_args()

# dep_method = args.dep_method
# use_filter = args.use_filter

dep_method = "surfaceWeighting" # "areaWeighting"
use_filter = 0


real_time_plotting = False

##########################
# Funnel Inputs
##########################
anodeVoltage = 0.0
cathodeVoltage = 0.0 

##########################
# Particle inputs
##########################
Iemit = 1e-3
n_macroparticles_per_step = 100
elec_temp = 1000.0  # K
emit_energy = 500.0  # [eV]


sigmaMax = 2.0
Emax = 300.0
sec_emit_energy = emit_energy
dep_nudge_n = 1.0
dep_split_weights = [0.25, 0.5, 0.25]
dep_split_spread = 1.0
max_electron_energy = max(emit_energy,sec_emit_energy) # [eV]
##########################
# numerics Inputs
##########################
# --- Grid
fulcrum = [0.0,0.0]
offset=1e-2
NDX=3

nx = 64
nz = nx/2

lx = 1.0e-3
lz = lx*nz/nx

# --- Number of time steps
nDumps = 10
max_steps = 200


##########################
# Dependent Variable calculation
##########################
dx = lx/nx
dz = lz/nz
lower_bound  = [-lx/2, 0.0]
upper_bound  = [lx/2, lz]

dt_frac = 0.95
dt = dt_frac*min(dx,dz)/energy_to_velocity(max(max_electron_energy,1.0))
if "total_time" in globals():
    max_steps = int(globals()["total_time"]/dt)
else:
    total_time = max_steps*dt

diagnostic_intervals = int(np.ceil((max_steps/nDumps)))
hist_intervals = min(100,diagnostic_intervals)
max_steps = diagnostic_intervals * nDumps  # recalculate so last dump is on last step
timeEmit = total_time/2
zDielectric = lz-3*dz
##########################
# Boundary Conditions
##########################

lower_bc = ["neumann", "dirichlet"]
upper_bc = ["neumann", "dirichlet"]
potential_lo_z=cathodeVoltage
potential_hi_z=anodeVoltage
lower_bc_parts = ["Absorbing", "Absorbing"]
upper_bc_parts = ["Absorbing", "Absorbing"]
 
##########################
# particle definitions
##########################
v_beam = energy_to_velocity(emit_energy)
v_rms_elec = np.sqrt(constants.kb * elec_temp / constants.m_e)
xEmission = lx/4
areaEmission = xEmission*2
maskFactor = 1.0 # areaEmission/xEmission
ncells_emission = areaEmission/dx
n_macroparticles_per_cell = max(int(round(n_macroparticles_per_step/ncells_emission)),1)  # fudge factor
plasma_flux = flux_from_current(Iemit,areaEmission,maskFactor,fudgeFactor=1.0)
plasma_flux = f"{plasma_flux}*heaviside({xEmission}-abs(x),1.0)"
plasma_flux = plasma_flux + f"*heaviside({timeEmit}-t,1.0)"
directed_velocity = [0.0, 0.0, v_beam]
# directed_velocity = list(directed_velocity) + [0.0]

particle_flux = picmi.AnalyticFluxDistribution(
    flux = plasma_flux,
    flux_normal_axis = 'z',
    surface_flux_position = 0.0,
    flux_direction = 1,
    lower_bound = lower_bound +[None],
    upper_bound = upper_bound +[None],
    rms_velocity=[v_rms_elec] * 3,
    directed_velocity=directed_velocity,
    # momentum_expressions=["0.0","0.0","x"]
    )

electrons = picmi.Species(
    #particle_type="electron", 
    name="electrons", 
    initial_distribution=particle_flux,
    mass = constants.m_e,
    charge = -constants.q_e,
    # warpx_save_particles_at_eb=True,
    )

##########################
# numerics components
##########################

grid = picmi.Cartesian2DGrid(
    number_of_cells=[nx,nz],
    lower_bound=lower_bound,
    upper_bound=upper_bound,
    lower_boundary_conditions=lower_bc,
    upper_boundary_conditions=upper_bc,
    lower_boundary_conditions_particles=lower_bc_parts,
    upper_boundary_conditions_particles=upper_bc_parts,
    warpx_potential_lo_z=potential_lo_z,
    warpx_potential_hi_z=potential_hi_z,
    )
solver = picmi.ElectrostaticSolver(
    grid=grid,
    method="Multigrid",                    
    required_precision=1e-4, 
    # warpx_absolute_tolerance=1e0,
    warpx_self_fields_verbosity = 0
    )

##########################
# add geometry
##########################   
# eb = picmi.EmbeddedBoundary(
#     implicit_function=f"z-{lz-dz}",
#     potential=anodeVoltage,
#     cover_multiple_cuts=1,
#     # particle_boundary_condition = "Absorbing"
#     )

# dielectric_sink = picmi.ParticleSink(
dielectric_sink = ParticleSink( 
    name='dielectric_sink',
    implicit_function=f"z-{zDielectric}" ,
    type="Absorbing"
    )

##########################
# setup features
##########################
layout_elec = picmi.PseudoRandomLayout(
    n_macroparticles_per_cell=n_macroparticles_per_cell, 
    grid=grid
    )


secEmit = SecondaryEmission(
    species0=electrons,
    sey_method="constant",
    sey_constant=0.0,
    sey_yield_max=sigmaMax,
    sey_energy_max=Emax,
    # sey_energy_thresh=5.0,
    sec_emit_energy=sec_emit_energy,
    sigma_energy = sec_emit_energy*0.0,
    sigma_theta_deg = 0.0,
    mask=None,
    # boundary="eb",
    boundary="dielectric_sink",
    dumprate=diagnostic_intervals,
    rhoSurf="rhoSurf",  # field name for surface charge, default "rhoSurf"
    dep_method = dep_method,
    # dep_method = "warpx",
    # dep_method = "areaWeighting",
    # dep_method = "areaWeightingQuad",
    # dep_method = "surfaceWeighting",
    # dep_method = "surfaceWeightingQuad",
    sink_buffer = dielectric_sink.buffer,
    dep_sink = dielectric_sink,
    dep_nudge_n = dep_nudge_n,
    dep_split_spread = dep_split_spread,
    dep_split_weights = dep_split_weights,
    dep_debug = False,
    debug=True
    )


##########################
# setup diagnostics
##########################
hist_io = io.VizSchema1D()
warpx_openpmd_backend = "bp5" #"h5"
warpx_format = "openpmd"

particle_diag = picmi.ParticleDiagnostic(
    name="diag1",
    period=diagnostic_intervals,
    data_list=['position','ux','uy','weighting'],
    warpx_format=warpx_format,
    warpx_openpmd_backend = warpx_openpmd_backend
    )
field_diag = picmi.FieldDiagnostic(
    name="diag1",
    grid=grid,
    period=diagnostic_intervals,
    data_list=["rho", "E",'phi'],
    # data_list=["E",'phi'],
    warpx_plot_raw_fields = False,
    warpx_format=warpx_format,
    warpx_openpmd_backend = warpx_openpmd_backend
    )
particle_count = picmi.ReducedDiagnostic(
    diag_type="ParticleNumber", 
    name="nElectrons",
    period = hist_intervals
    )


# ebCurrent = hist.CurrentAbs(
#     name='ebCurrent',
#     species=electrons, 
#     boundary=["eb"],
#     save_period=diagnostic_intervals,
#     io=hist_io,
#     mask = None
#     )

boundary_diag = picmi.ParticleBoundaryScrapingDiagnostic(
    name="boundary_diag",
    period=max_steps,
    species=[electrons],
    warpx_format="openpmd",
    warpx_openpmd_backend="h5",
)


##########################
# simulation setup
##########################

sim = picmi.Simulation(
    solver=solver,
    max_steps=max_steps,
    verbose=False,
    time_step_size=dt,
    # warpx_embedded_boundary=eb,
    #warpx_amrex_the_arena_is_managed=1,
    # warpx_load_balance_intervals = "200:200, 500:500, 10000:10000, 50000::50000"
    #warpx_load_balance_intervals = "300::300"
    )
##########################
# add features
##########################
sim.add_species(electrons,layout=layout_elec)
sim.add_diagnostic(particle_diag)
sim.add_diagnostic(field_diag)
sim.add_diagnostic(particle_count)
# sim.add_particle_sink(dielectric_sink)
dielectric_sink.pre_initialize(sim)
field_io = io.OpenPMD(parallel_write=False)
rhoSurfaceDiag = field.Field(name="rhoSurf",
                      io=field_io,
                      save_period = diagnostic_intervals,
                      to_center = True
                      )
##########################
# simulation run
##########################
delete_diagnostics(ignore_list=['geo','*.pvsm'])

##### pre initialization
if real_time_plotting:
    plotter = InSituMPL(backend="qtagg")
    particleIS = InSituParticles(electrons,aspect_ratio='equal')
    plotter.add_fig(particleIS)
    plotter.pre_initialize(sim)

secEmit.pre_initialize(sim)
# ebCurrent.pre_initialize(sim)

rhoSurfaceDiag.pre_initialize(sim)
memory.setup_buffer_manager(sim,clear_period=1)
save_pywarpx_inputs()

##### Run

    
# initialization
sim.initialize_inputs()
sim.initialize_warpx()
# run steps
sim.step(max_steps)

# end
if real_time_plotting:
    plotter.close()
