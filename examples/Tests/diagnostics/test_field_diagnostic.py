#!/usr/bin/env python3
#%matplotlib qt
import numpy as np

from pywarpx import  picmi

from wxutils.utils import delete_diagnostics,save_pywarpx_inputs
from wxutils.diag import io,field
constants = picmi.constants


##########################
# plasma parameters
##########################
voltage = 0.0
length = 1e-2
##########################
# numerics parameters
##########################

# --- Number of time steps
max_steps = 100
nDumps = 5
diagnostic_intervals = (max_steps/nDumps)

# --- Grid
nx = 64
nz = nx

xmin = -length/2
zmin = -length/2
xmax = length/2
zmax = length/2

dx = (xmax-xmin)/nx
dz = (zmax-zmin)/nz

number_per_cell = 10
number_per_cell_each_dim = [np.sqrt(number_per_cell)]*2

dt = 1e-10
total_time = max_steps*dt



##########################
# numerics components
##########################

grid = picmi.Cartesian2DGrid(
    number_of_cells=[nx, nz],
    warpx_max_grid_size=32,
    lower_bound=[xmin, zmin],
    upper_bound=[xmax, zmax],
    bc_xmin="dirichlet",
    bc_xmax="dirichlet",
    bc_ymin="dirichlet",
    bc_ymax="dirichlet",
    lower_boundary_conditions_particles=["absorbing", "absorbing"],
    upper_boundary_conditions_particles=["absorbing", "absorbing"],
    # lower_boundary_conditions=["periodic","periodic"],
    # upper_boundary_conditions=["periodic","periodic"],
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
radius = (xmax-xmin)/4
eb = picmi.EmbeddedBoundary(
    implicit_function=f"{radius}^2-x^2-z^2",
    potential=10.0,
    cover_multiple_cuts=1,
    )


##########################
# diagnostics
##########################

field_diag = picmi.FieldDiagnostic(
    name="diag1",
    grid=grid,
    period=diagnostic_intervals,
    # data_list=["rho_electrons", "rho", "E",'phi'],
    data_list=["rho", "E",'phi'],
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
    warpx_embedded_boundary=eb,
)

##########################
# add diagnostics
##########################
delete_diagnostics(ignore_list=['geo','*.pvsm'])

sim.add_diagnostic(field_diag)

field_io = io.OpenPMD(parallel_write=False)
fieldDiag = field.Field(name="Efield_fp",
                               io=field_io,
                               comps=["x","y","z"],
                               save_period = diagnostic_intervals,
                               to_center = True,
                               )

##########################
# add features
##########################
fieldDiag.pre_initialize(sim)      # called after deposit_ions to have rho field initialized

##########################
# In-Situ Setup
##########################



##########################
# simulation run
##########################

save_pywarpx_inputs()
sim.step(max_steps)

#print(neutral_accumulator)