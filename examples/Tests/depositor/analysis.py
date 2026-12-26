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

# Get references to the scalar mesh components
rho_rc = it.meshes["rho_he_ions"][io.Mesh_Record_Component.SCALAR]
rho2_rc = it2.meshes["rho_he_ions2"][io.Mesh_Record_Component.SCALAR]

# Schedule both reads, then flush once
rho = rho_rc.load_chunk()
rho2 = rho2_rc.load_chunk()
series.flush()
series2.flush()

# Convert to SI units (usually 1.0 in WarpX, but safe to include)
rho = rho * rho_rc.unit_SI
rho2 = rho2 * rho2_rc.unit_SI

series.close()
series2.close()

# Compare
diff = rho - rho2
max_abs_diff = np.max(np.abs(diff))
rel_diff = np.linalg.norm(diff) / np.linalg.norm(rho) if np.linalg.norm(rho) != 0 else np.nan

print(f"shapes: rho={rho.shape}, rho_he_ions={rho2.shape}")
print(f"min/max rho_he_ions:         {rho.min():.3e} / {rho.max():.3e}")
print(f"min/max rho_he_ions2: {rho2.min():.3e} / {rho2.max():.3e}")
print(f"max |diff|:          {max_abs_diff:.3e}")
print(f"L2 relative diff:    {rel_diff:.3e}")
print(f"allclose (1e-12):    {np.allclose(rho, rho2, rtol=1e-12, atol=1e-12)}")