# -*- coding: utf-8 -*-
import os
import numpy as np
import openpmd_api as io
import h5py

filename = "diags/history.vsh5"
boundary_dir = "./diags/boundary_diag/particles_at_zhi/"
series_path = os.path.join(boundary_dir, "openpmd_%T.h5")

h5 = h5py.File(filename, "r")
series = io.Series(series_path, io.Access.read_only)

try:
    myCurrent = np.asarray(h5["zhiCurrent"][()]).squeeze()
    iters = sorted(series.iterations)
    assert len(iters) >= 2, "Need at least 2 iterations to infer dt."

    # Infer dt from two consecutive iterations
    t0 = series.iterations[iters[0]].time * series.iterations[iters[0]].time_unit_SI
    t1 = series.iterations[iters[1]].time * series.iterations[iters[1]].time_unit_SI
    dt = (t1 - t0) / (iters[1] - iters[0])

    q_e = -1.602176634e-19  # electron charge in C
    diffs = []
    i_mine_list = []
    i_diag_list = []

    print(f"{'step':>4s} | {'I_myCurrent (A)':>15s} | {'I_diag (A)':>15s} | {'diff (A)':>12s} | {'rel_err':>8s}")
    print("-" * 66)

    for step in iters:
        it = series.iterations[step]
        if "electrons" not in it.particles:
            continue

        pt = it.particles["electrons"]
        w = pt["weighting"][io.Mesh_Record_Component.SCALAR].load_chunk()
        series.flush()

        i_diag = (np.sum(w) * q_e) / dt

        assert 0 <= step - 1 < len(myCurrent), (
            f"step {step} is out of bounds for myCurrent (len={len(myCurrent)})"
        )
        i_mine = myCurrent[step - 1]
        diff = abs(i_mine) - abs(i_diag)
        rel_err = abs(diff) / abs(i_diag) if i_diag != 0 else 0.0

        # Assert exact parity on every single step (including sign)
        assert np.isclose(i_mine, i_diag, rtol=1e-12, atol=1e-15), (
            f"Mismatch at step {step}: myCurrent={i_mine:.6e} A, I_diag={i_diag:.6e} A"
        )

        diffs.append(abs(diff))
        i_mine_list.append(i_mine)
        i_diag_list.append(i_diag)

        # Print every 5th step, plus the first and last scraped steps
        if step % 5 == 0 or step == iters[0] or step == iters[-1]:
            print(f"{step:4d} | {i_mine:15.6e} | {i_diag:15.6e} | {diff:12.4e} | {rel_err:7.2%}")

    assert len(diffs) > 0, "No matching electron steps were found."
    assert np.allclose(i_mine_list, i_diag_list, rtol=1e-12, atol=1e-15), (
        "Aggregate current arrays do not match!"
    )

    print(f"\nALL ASSERTIONS PASSED ({len(diffs)} steps checked)")
    print(f"Max abs diff = {max(diffs):.4e} A, Mean abs diff = {np.mean(diffs):.4e} A")

finally:
    series.close()
    h5.close()