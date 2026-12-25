# -*- coding: utf-8 -*-

#!/usr/bin/env python3
#%matplotlib qt
import numpy as np
from datetime import datetime
from pywarpx import picmi
import pywarpx
import time

from wxutils.features.secondaryEmission import SecondaryEmission
from wxutils.ops.physics import energy_to_velocity
from wxutils.ops.calc import flux_from_current
from wxutils.diag.insitu import InSituMPL,InSituParticles
from wxutils.diag import hist,io,field
# from wxutils.diag.field import Diagnostic2D
from wxutils.utils import delete_diagnostics,save_pywarpx_inputs
from dmanage.dispatch import load_job_config
import wxutils.mpitools as mpit
import wxutils.memory as memory

    
constants = picmi.constants
real_time_plotting = False

##########################
# Funnel Inputs
##########################
anodeVoltage = 100
cathodeVoltage = 0.0 

##########################
# Particle inputs
##########################
Iemit = 3.
n_macroparticles_per_step = 10
elec_temp = 1000.0  # K
beam_energy = 50.0  # [eV]
max_beam_energy = anodeVoltage + beam_energy # [eV]

sigmaMax = 2.0
Emax = 300.0

dep_nudge_n = 1.0
dep_split_weights = [0.25, 0.5, 0.25]
dep_split_spread = 1.0
##########################
# numerics Inputs
##########################
# --- Grid
fulcrum = [0.0,0.0]
offset=1e-2
NDX=3

# --- Number of time steps
nDumps = 100
max_steps = 20000

nx = 64
nz = nx

lx = 1.0e-3
lz = lx

##########################
# Dependent Variable calculation
##########################
# load_job_config()    # supports injecting parameters from WarpXDispatchDaemon
dx = lx/nx
dz = lz/nz
lower_bound  = [0.0, 0.0]
upper_bound  = [lx, lz]

dt_frac = 0.95
dt = dt_frac*min(dx,dz)/energy_to_velocity(max(max_beam_energy,1.0))
if "total_time" in globals():
    max_steps = int(globals()["total_time"]/dt)
else:
    total_time = max_steps*dt

diagnostic_intervals = int(np.ceil((max_steps/nDumps)))
hist_intervals = min(100,diagnostic_intervals)
max_steps = diagnostic_intervals * nDumps  # recalculate so last dump is on last step


lower_bc = ["neumann", "dirichlet"]
upper_bc = ["neumann", "dirichlet"]
potential_lo_z=cathodeVoltage
potential_hi_z=anodeVoltage
lower_bc_parts = ["Absorbing", "Absorbing"]
upper_bc_parts = ["Absorbing", "Absorbing"]


dielectric_expr = f"x-{lx}*0.75"
    
##########################
# particle definitions
##########################
v_beam = energy_to_velocity(beam_energy)
v_rms_elec = np.sqrt(constants.kb * elec_temp / constants.m_e)
xEmission = lx/5
areaEmission = xEmission
maskFactor = areaEmission/xEmission
ncells_emission = areaEmission/dx
n_macroparticles_per_cell = max(int(round(n_macroparticles_per_step/ncells_emission)),1)  # fudge factor
plasma_flux = flux_from_current(Iemit,areaEmission,maskFactor,fudgeFactor=1.0)
plasma_flux = f"{plasma_flux}*heaviside({xEmission}-abs(x),1.0)"
directed_velocity = [v_beam, 0.0, v_beam]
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
    )

electrons = picmi.Species(
    #particle_type="electron", 
    name="electrons", 
    initial_distribution=particle_flux,
    mass = constants.m_e,
    charge = -constants.q_e,
    warpx_save_particles_at_eb=True,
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
#     implicit_function=geo.gen_eb_exp(),
#     potential=geo.gen_eb_potential(cathodeVoltage,anodeVoltage,hopVoltage),
#     cover_multiple_cuts=1,
#     particle_boundary_condition = "Transparent"
#     )
dielectric_sink = picmi.ParticleSink(
    name='dielectric_sink',
    implicit_function= dielectric_expr,
    type="Absorbing"
    )

##########################
# setup features
##########################
layout_elec = picmi.PseudoRandomLayout(
    n_macroparticles_per_cell=n_macroparticles_per_cell, 
    grid=grid
    )

dielectrics = pywarpx.warpx.get_bucket("dielectrics")
dielectrics.names = ["funnel"]
funnel = pywarpx.warpx.get_bucket("funnel")
funnel.implicit_function = dielectric_expr
funnel.permittivity = 7.2

secEmit = SecondaryEmission(
    species0=electrons,
    sey_yield_max=sigmaMax,
    sey_energy_max=Emax,
    # sey_energy_thresh=5.0,
    sec_emit_energy=5.0,
    sigma_energy = 5.0*.1,
    sigma_theta_deg = 10.0,
    mask=None,
    boundary="eb",
    dumprate=diagnostic_intervals,
    # dep_method = "warpx",
    dep_method = "areaWeighting",
    # dep_method = "areaWeightingQuad",
    # dep_method = "surfaceWeighting",
    # dep_method = "surfaceWeightingQuad",
    dep_sink = dielectric_sink,
    dep_nudge_n = dep_nudge_n,
    dep_split_spread = dep_split_spread,
    dep_split_weights = dep_split_weights,
    dep_debug = True,
    debug=False
    )


##########################
# setup diagnostics
##########################
hist_io = io.VizSchema1D()
field_io = io.OpenPMD(parallel_write=False)
warpx_openpmd_backend = "h5"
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
    data_list=["rho", "E",'phi','dielectric_epsilon'],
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

anodeCurrent = hist.CurrentAbs(
    name='anodeCurrent',
    species=electrons, 
    boundary=["z_hi"],
    save_period=diagnostic_intervals,
    io=hist_io,
    mask = None
    )

rhoSurfFieldDiag = field.Field(name="rho_surf",
                               io=field_io,
                               save_period = diagnostic_intervals,
                               to_center = True
                               )

# for testing
EFieldDiag = field.Field(name="Efield_fp",
                               io=field_io,
                               comps=["x","y","z"],
                               save_period = diagnostic_intervals,
                               to_center = True,
                               )

ebCurrent = hist.CurrentAbs(
    name='ebCurrent',
    species=electrons,
    boundary=["eb"],
    save_period=diagnostic_intervals,
    io=hist_io,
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
sim.add_particle_sink(dielectric_sink)
sim.add_diagnostic(particle_diag)
sim.add_diagnostic(field_diag)
sim.add_diagnostic(particle_count)

##########################
# simulation run
##########################
# gen_vtk(implicit_hop,grid,"hopElectrode_rot.vtk")
# gen_vtk(implicit_sink,grid,"dielectricSink_rot.vtk")
delete_diagnostics(ignore_list=['geo','*.pvsm'])
# geo.gen_vtk(enhanceFactor=2.0)
##### pre initialization

plotter = InSituMPL()
if real_time_plotting:
    particleIS = InSituParticles(electrons,aspect_ratio='equal')
    plotter.add_fig(particleIS)
    plotter.pre_initialize(sim)

secEmit.pre_initialize(sim)
rhoSurfFieldDiag.pre_initialize(sim)
anodeCurrent.pre_initialize(sim)
ebCurrent.pre_initialize(sim)
memory.setup_buffer_manager(sim,clear_period=1)
save_pywarpx_inputs()

##### Run
if mpit.get_rank() == 0:
    start_time = time.time()
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"Start: {now}", flush=True)
    print(f"nx, nz: {nx}, {nz}", flush=True)
    print(f"Number of steps: {max_steps}", flush=True)
    
# initialization
sim.initialize_inputs()
sim.initialize_warpx()
# run steps
sim.step(max_steps)

# end
if mpit.get_rank() == 0:
    exec_time = time.time() - start_time
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"End: {now}", flush=True)
    print(f"Execution time: {exec_time:0.2f}", flush=True)

# time.sleep(3)
plotter.close()
