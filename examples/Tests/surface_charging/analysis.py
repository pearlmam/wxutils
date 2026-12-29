# -*- coding: utf-8 -*-
import numpy as np
import openpmd_api as io
import json

with open('pywarpx_used_inputs.json', 'r', encoding='utf-8') as f:
    data = json.load(f)
    timeEmit = data["timeEmit"]
    Iemit = data["Iemit"]
    total_time = data["total_time"]
    zDielectric = data["zDielectric"]

diag_path="diags/diag2/openpmd_%T.bp5"
key="rhoSurf"
rtol=1e-12
atol=0
series = io.Series(diag_path, io.Access.read_only)



# try:
#     iters = sorted(series.iterations)
#     print("Available iterations (diag2):", iters)

#     # Grab the final iteration
#     it = series.iterations[iters[-1]]
#     mesh = it.meshes[key]

#     # For scalar fields like rhoSurf, the component is usually None (or key itself)
#     comp = mesh[io.Mesh_Record_Component.SCALAR] if io.Mesh_Record_Component.SCALAR in mesh else mesh[list(mesh.keys())[0]]

#     rho_data = comp.load_chunk()
#     series.flush()

#     # Cell volume dV from openPMD grid_spacing (and unit_SI if needed)
#     grid_spacing = np.array(mesh.grid_spacing) * mesh.grid_unit_SI
#     dV = np.prod(grid_spacing)

#     # Convert to SI (C/m^3) if unit_SI != 1
#     rho_si = rho_data * comp.unit_SI

#     Q_sim = np.sum(rho_si) * dV
#     Q_expected = Iemit * timeEmit
    
#     for it_num in iters:
#         it = series.iterations[it_num]
#         t = it.time * it.time_unit_SI
#         m = it.meshes[key]
#         c = m[io.Mesh_Record_Component.SCALAR] if io.Mesh_Record_Component.SCALAR in m else m[list(m.keys())[0]]
#         data = c.load_chunk()
#         series.flush()
#         gs = np.array(m.grid_spacing) * m.grid_unit_SI
#         q = np.sum(data * c.unit_SI) * np.prod(gs)
#         print(f"iter {it_num:3d} | t = {t:.3e} s | Q = {q:.4e} C | ratio = {abs(q)/abs(Q_expected):.4f}")
#     print(f"Q_sim      = {Q_sim:.6e} C")
#     print(f"Q_expected = {Q_expected:.6e} C")

#     assert np.isclose(abs(Q_sim), abs(Q_expected), rtol=rtol, atol=atol), (
#         f"Charge mismatch: Q_sim={Q_sim:.3e} C, Q_expected={Q_expected:.3e} C"
#     )
#     print("PASS: Accumulated charge matches expected value.")
    
    

# finally:
#     series.close()