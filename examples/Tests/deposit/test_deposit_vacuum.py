#!/usr/bin/env python3
#%matplotlib qt
import numpy as np
import copy
import argparse

from pywarpx import  picmi

from wxutils.utils import delete_diagnostics,save_pywarpx_inputs
from wxutils.features.deposit import Deposit
from wxutils.ops.physics import energy_to_velocity
from wxutils.diag import io,field
from wxutils.diag.insitu import InSituMPL,InSituParticles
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

dep_method = args.dep_method
use_filter = args.use_filter

# dep_method = "areaWeighting"
# use_filter = 0

real_time_plotting = False
Navg = 100
##########################
# plasma parameters
##########################
voltage = 0.0
gas_temp = 300.0  # K
pressure_torr = 100e-3 # Torr 100e-3
pressure_pascal = (101325.0 / 760.0) * pressure_torr
gas_density = pressure_pascal/constants.kb/gas_temp
# gas_density = 9.64e20

mass_ion = 6.646475849910765e-27  # kg

plasma_density = 1e17 # 1e12
elec_temp = 2  # eV   , 20
ion_temp = 0.02 # 0.02  # eV

wp = np.sqrt(plasma_density*constants.q_e**2/constants.ep0/constants.m_e)
debye = np.sqrt(constants.ep0*elec_temp/plasma_density/constants.q_e)
dx_min = debye/2
##########################
# numerics parameters
##########################

# --- Number of time steps
max_steps = 100
nDumps = 10
diagnostic_intervals = (max_steps/nDumps)

# --- Grid
nx = 64
ny = 16

gap = dx_min*nx*0.5  # m

xmin = 0.0
ymin = 0.0
xmax = gap
ymax = gap / nx * ny

dx = (xmax-xmin)/nx
dy = (ymax-ymin)/ny

number_per_cell = 10
number_per_cell_each_dim = [np.sqrt(number_per_cell)]*2

dt_frac = 0.95
dt_vel = dt_frac*dx/energy_to_velocity(max(elec_temp,0.01))
dt_wp = dt_frac*2/wp
dt = min(dt_vel,dt_wp)
total_time = max_steps*dt

##########################
# particle definitions
##########################
# v_rms_elec = np.sqrt(constants.kb * elec_temp / constants.m_e)
v_rms_elec = energy_to_velocity(max(elec_temp/2,0.00))  # divide by 2 because maxwellian
v_rms_ion = energy_to_velocity(max(ion_temp/2,0.00),mass=mass_ion)

elec_dist = picmi.UniformDistribution(
    density=plasma_density,
    upper_bound=[None] * 3,
    rms_velocity=[v_rms_elec] * 3,
    directed_velocity=[0.0, 0.0, 0.0],
)
ion_dist = copy.deepcopy(elec_dist)
ion_dist.rms_velocity = [v_rms_ion] * 3

electrons = picmi.Species(
    particle_type="electron", name="electrons", initial_distribution=elec_dist,
    warpx_save_particles_at_xlo=True,
    warpx_save_particles_at_xhi=True,
    extra_real_attributes={
        "vx": "ux / sqrt(1.0 + (ux^2 + uy^2 + uz^2)/clight^2)",
        "vy": "uy / sqrt(1.0 + (ux^2 + uy^2 + uz^2)/clight^2)",
        "vz": "uz / sqrt(1.0 + (ux^2 + uy^2 + uz^2)/clight^2)",
    },
)

ions = picmi.Species(
    particle_type="He",
    name="he_ions",
    charge="q_e",
    initial_distribution=ion_dist,
    warpx_save_particles_at_xlo=True,
    warpx_save_particles_at_xhi=True,
    extra_real_attributes={
        "vx": "ux / sqrt(1.0 + (ux^2 + uy^2 + uz^2)/clight^2)",
        "vy": "uy / sqrt(1.0 + (ux^2 + uy^2 + uz^2)/clight^2)",
        "vz": "uz / sqrt(1.0 + (ux^2 + uy^2 + uz^2)/clight^2)",
    },
)

##########################
# numerics components
##########################

grid = picmi.Cartesian2DGrid(
    number_of_cells=[nx, ny],
    warpx_max_grid_size=32,
    lower_bound=[xmin, ymin],
    upper_bound=[xmax, ymax],
    # bc_xmin="dirichlet",
    # bc_xmax="dirichlet",
    # bc_ymin="periodic",
    # bc_ymax="periodic",
    lower_boundary_conditions=["dirichlet","periodic"],
    upper_boundary_conditions=["dirichlet","periodic"],
    lower_boundary_conditions_particles=["absorbing", "periodic"],
    upper_boundary_conditions_particles=["absorbing", "periodic"],
    # warpx_potential_lo_x=0.0,
    warpx_potential_hi_x=voltage
)

solver = picmi.ElectrostaticSolver(
    grid=grid,
    method="Multigrid",                    
    required_precision=1e-5, 
    warpx_absolute_tolerance=1e2,
    warpx_self_fields_verbosity = 0
)
    
    
##########################
# setup features
##########################

# deposit_electrons = Deposit(rho="rho_electrons2",method="warpx",species=electrons)
# deposit_ions = Deposit(rho="custom_rho_he_ions",method="areaWeighting",species=ions)
deposit_ions = Deposit(rho="custom_rho_he_ions",method=dep_method,species=ions,debug=False)

##########################
# diagnostics
##########################

particle_diag = picmi.ParticleDiagnostic(
    name="diag1",
    period=diagnostic_intervals,
    data_list=['position','vx','vy','vz','momentum','weighting'],
    warpx_format='openpmd',
    
)

field_diag = picmi.FieldDiagnostic(
    name="diag1",
    grid=grid,
    period=diagnostic_intervals,
    # data_list=["rho_electrons", "rho", "E",'phi'],
    data_list=["rho_he_ions","rho", "E",'phi'],
    # data_list=["E",'phi'],
    warpx_format='openpmd'
)


##########################
# simulation setup
##########################
layout_elec = picmi.PseudoRandomLayout(n_macroparticles_per_cell=number_per_cell, grid=grid)
layout_ion = picmi.PseudoRandomLayout(n_macroparticles_per_cell=number_per_cell, grid=grid)


sim = picmi.Simulation(
    solver=solver,
    max_steps=max_steps,
    verbose=False,
    time_step_size=dt,
    warpx_use_filter=use_filter, 
)

# sim.add_species(
#     electrons,
#     layout=layout_elec
# )
sim.add_species(
    ions,
    layout=layout_ion,
)

##########################
# add diagnostics
##########################
delete_diagnostics(ignore_list=['geo','*.pvsm'])

sim.add_diagnostic(particle_diag)
sim.add_diagnostic(field_diag)

field_io = io.OpenPMD(parallel_write=False)
rhoDiag = field.Field(name="custom_rho_he_ions",
                      io=field_io,
                      save_period = diagnostic_intervals,
                      to_center = True
                      )

##########################
# add features
##########################

# deposit_electrons.pre_initialize(sim)
deposit_ions.pre_initialize(sim)
rhoDiag.pre_initialize(sim)      # called after deposit_ions to have rho field initialized

##########################
# In-Situ Setup
##########################

### matplotlib
if real_time_plotting:
    plotter = InSituMPL(backend="qtagg")
    particleIS = InSituParticles(ions,aspect_ratio='equal')
    plotter.add_fig(particleIS)
    plotter.pre_initialize(sim)

##########################
# simulation run
##########################

save_pywarpx_inputs()
sim.step(max_steps)
if real_time_plotting:
    plotter.save()
    plotter.close()
#print(neutral_accumulator)