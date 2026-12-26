# -*- coding: utf-8 -*-
import numpy as np
import openpmd_api as io

filename = "diags/diag1/openpmd_%T.bp5"
# Path to your .bp5 directory or pattern (e.g., "diags/diag1/openpmd_%T.bp5" or "openpmd_000100.bp5")
series = io.Series(filename, io.Access.read_only)

filename = "diags/diag2/openpmd_%T.bp5"
# Path to your .bp5 directory or pattern (e.g., "diags/diag1/openpmd_%T.bp5" or "openpmd_000100.bp5")
series2 = io.Series(filename, io.Access.read_only)

# Pick an iteration (e.g., the first or last one)
iterations = list(series.iterations)
print("Available iterations:", iterations)

it = series.iterations[iterations[-1]]  # load the last iteration
it2 = series2.iterations[iterations[-1]]  # load the last iteration


# Inspect available fields (meshes)
print("Available meshes:", list(it.meshes))
print("Available meshes:", list(it2.meshes))

key = "E"
key2 = "Efield_fp"
# Get references to the scalar mesh components
mesh = it.meshes[key]
mesh2 = it2.meshes[key2]

# Schedule both reads, then flush once
data = {comp: mesh[comp].load_chunk() for comp in mesh}
data2 = {comp: mesh2[comp].load_chunk() for comp in mesh2}
units = {comp: mesh[comp].unit_SI for comp in mesh}
units2 = {comp: mesh2[comp].unit_SI for comp in mesh2}

series.flush()
series2.flush()
series.close()
series2.close()

# Compare each component
print(f"diag1 components: {list(data.keys())}")
print(f"diag2 components: {list(data2.keys())}\n")

for comp in data:
    if comp not in data2:
        print(f"[{comp}] missing in diag2")
        continue

    f1 = data[comp] * units[comp]
    f2 = data2[comp] * units2[comp]

    if f1.shape != f2.shape:
        print(f"[{comp}] shape mismatch: field={f1.shape}, field2={f2.shape}")
        continue

    diff = f1 - f2
    max_abs_diff = np.max(np.abs(diff))
    norm1 = np.linalg.norm(f1)
    rel_diff = np.linalg.norm(diff) / norm1 if norm1 != 0 else np.nan

    print(f"--- Component: {comp} ---")
    print(f"  shapes:           field={f1.shape}, field2={f2.shape}")
    print(f"  min/max field:    {f1.min():.3e} / {f1.max():.3e}")
    print(f"  min/max field2:   {f2.min():.3e} / {f2.max():.3e}")
    print(f"  max |diff|:       {max_abs_diff:.3e}")
    print(f"  L2 relative diff: {rel_diff:.3e}")
    print(f"  allclose (1e-12): {np.allclose(f1, f2, rtol=1e-12, atol=1e-12)}")
    
    
    
##### metadata
# Same iterations written
assert list(series.iterations) == list(series2.iterations), "Iteration mismatch"

# Matching component keys (e.g., ['x', 'y', 'z'])
assert set(mesh) == set(mesh2), (
    f"Component keys mismatch: {list(mesh)} vs {list(mesh2)}"
)

# Matching axis labels & order (['z', 'x'])
assert list(mesh.axis_labels) == list(mesh2.axis_labels), (
    f"Axis labels mismatch: {mesh.axis_labels} vs {mesh2.axis_labels}"
)

# Matching grid spacing and origin
assert np.allclose(mesh.grid_spacing, mesh2.grid_spacing, rtol=1e-12, atol=0.0), "grid_spacing mismatch"
assert np.allclose(mesh.grid_global_offset, mesh2.grid_global_offset, rtol=1e-12, atol=0.0), "grid_global_offset mismatch"

# Matching SI units and staggering positions per component
for comp in mesh:
    assert np.isclose(mesh[comp].unit_SI, mesh2[comp].unit_SI, rtol=1e-12), f"{comp} unit_SI mismatch"
    assert np.allclose(mesh[comp].position, mesh2[comp].position, atol=1e-12), f"{comp} position (centering) mismatch"
    

##### array layout
for comp in data:
    f1 = data[comp] * units[comp]
    f2 = data2[comp] * units2[comp]

    # Exact shape match: (Nz, Nx)
    assert f1.shape == f2.shape, f"[{comp}] shape mismatch: {f1.shape} vs {f2.shape}"

    # No NaNs or Infs
    assert np.all(np.isfinite(f2)), f"[{comp}] diag2 contains NaN or Inf"

    # Non-trivial field check (prevents false pass on two all-zero arrays)
    # Only enforce on active components (e.g., x and z in 2D)
    # assert np.linalg.norm(f1) > 0, f"[{comp}] reference field is identically zero"
    
    
##### numerical accuracy
for comp in data:
    f1 = data[comp] * units[comp]
    f2 = data2[comp] * units2[comp]

    # Exact / tight match (identical in-house fields)
    np.testing.assert_allclose(
        f2, f1,
        rtol=1e-12,
        atol=1e-12,
        err_msg=f"Field mismatch on component '{comp}'"
    )

