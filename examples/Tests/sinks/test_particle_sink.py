#!/usr/bin/env python3
import numpy as np
from pywarpx import picmi
from wxutils.features.sink import ParticleSink  # adjust import path as needed
import argparse
from wxutils.utils import save_pywarpx_inputs

parser = argparse.ArgumentParser()
parser.add_argument(
    "--expression",
    type=str,
    default=None,
    help="2D implicit sink expression in terms of x and z (f > 0 is inside sink)",
)
z_wall = 0.7
args = parser.parse_args()
sink_fn =  args.expression if args.expression else f"z-{z_wall}"
species ="electrons"
# -----------------------------
# Simulation parameters
# -----------------------------
nx, nz = 16, 16
x_lo, x_hi = 0.0, 1.0
z_lo, z_hi = 0.0, 1.0
dt = 1.0e-9
max_steps = 3

# # Flat horizontal sink at z >= z_wall (inside domain so walls don't interfere)
z_wall = 0.7
# def sink_fn(x, z):
#     return z - z_wall  # > 0 means inside sink, outward normal is (0, -1)

# Desired coordinate velocities (m/s)
vx_mag = 0.5e6
vz_mag = 1.0e6

# Hit at t = 2.25 * dt (during step 3) -> deltaTimeScraped = 0.25 * dt
t_hit_expected = 2.25 * dt
x_hit_expected = 0.5
z_hit_expected = z_wall

c = 299792458.0
beta2 = (vx_mag**2 + vz_mag**2) / c**2
gamma = 1.0 / np.sqrt(1.0 - beta2)

# -----------------------------
# Grid & Solver
# -----------------------------
grid = picmi.Cartesian2DGrid(
    number_of_cells=[nx, nz],
    lower_bound=[x_lo, z_lo],
    upper_bound=[x_hi, z_hi],
    lower_boundary_conditions=["dirichlet", "dirichlet"],
    upper_boundary_conditions=["dirichlet", "dirichlet"],
    lower_boundary_conditions_particles=["absorbing", "absorbing"],
    upper_boundary_conditions_particles=["absorbing", "absorbing"],
)
solver = picmi.ElectrostaticSolver(grid=grid, method="Multigrid")

# -----------------------------
# Species: 2 electrons aimed at (0.5, z_wall) from opposite x angles
# -----------------------------
x0 = np.array([
    x_hit_expected - vx_mag * t_hit_expected,  # approaching from left (+vx, +vz)
    x_hit_expected + vx_mag * t_hit_expected,  # approaching from right (-vx, +vz)
])
z0 = np.array([
    z_hit_expected - vz_mag * t_hit_expected,
    z_hit_expected - vz_mag * t_hit_expected,
])
ux0 = gamma * np.array([+vx_mag, -vx_mag])
uy0 = np.zeros_like(x0)
uz0 = gamma * np.array([+vz_mag, +vz_mag])

electrons = picmi.Species(
    particle_type="electron",
    name="electrons",
    initial_distribution=picmi.ParticleListDistribution(
        x=x0, z=z0, ux=ux0, uy=uy0, uz=uz0, weight=np.ones_like(x0)
    ),
)

sim = picmi.Simulation(solver=solver, time_step_size=dt, max_steps=max_steps)
sim.add_species(electrons, layout=picmi.PseudoRandomLayout(n_macroparticles=2))

# Attach your custom ParticleSink
sink = ParticleSink(
    name="sink",
    implicit_function=sink_fn,
    species=[electrons],
    save_path="./diags/sink",
)
sink.pre_initialize(sim)
save_pywarpx_inputs()
sim.step(max_steps)

# Check results directly from the accumulated buffer
data = sink.get_buffer("electrons")
print("Expected x_hit :", x_hit_expected, "| Got:", data["x"])
print("Expected z_hit :", z_hit_expected, "| Got:", data["z"])
print("Expected nx,nz : (0.0, -1.0) | Got:", list(zip(data["nx"], data["nz"])))
print("Expected dt_scr:", 0.25 * dt,      "| Got:", data["deltaTimeScraped"])
print("Expected t_scr :", t_hit_expected, "| Got:", data["timeScraped"])
print("Expected step  :", max_steps,      "| Got:", data["stepScraped"])

sink.save()
sink.close()