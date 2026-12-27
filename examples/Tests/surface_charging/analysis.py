# -*- coding: utf-8 -*-
import numpy as np
import openpmd_api as io


def test_custom_rho_deposit(
    diag1_path="diags/diag1/openpmd_%T.bp5",
    diag2_path="diags/diag2/openpmd_%T.bp5",
    key="rho",
    key2="rhoSurf",
    rtol=1e-12,
    atol=1e-12,
):
    series = io.Series(diag1_path, io.Access.read_only)
    series2 = io.Series(diag2_path, io.Access.read_only)

    try:
        iters1 = sorted(series.iterations)
        iters2 = sorted(series2.iterations)
        print("Available iterations (diag1):", iters1)
        print("Available iterations (diag2):", iters2)

        assert len(iters1) > 0, "diag1 has no iterations"
        assert iters1 == iters2, f"Iteration mismatch: diag1={iters1}, diag2={iters2}"


        step = iters1[-1]
        it = series.iterations[step]
        it2 = series2.iterations[step]

        meshes1 = list(it.meshes)
        meshes2 = list(it2.meshes)
        assert key in meshes1, f"Missing '{key}' in diag1 meshes: {meshes1}"
        assert key2 in meshes2, f"Missing '{key2}' in diag2 meshes: {meshes2}"

        m1 = it.meshes[key]
        m2 = it2.meshes[key2]

        # Metadata checks
        axis_labels1 = list(m1.axis_labels)
        axis_labels2 = list(m2.axis_labels)
        assert axis_labels1 == axis_labels2, (
            f"Axis label mismatch: {axis_labels1} != {axis_labels2}"
        )
        assert np.allclose(m1.grid_spacing, m2.grid_spacing, rtol=1e-12, atol=0.0), (
            f"Grid spacing mismatch: {m1.grid_spacing} vs {m2.grid_spacing}"
        )
        assert np.allclose(
            m1.grid_global_offset, m2.grid_global_offset, rtol=1e-12, atol=1e-15
        ), f"Grid offset mismatch: {m1.grid_global_offset} vs {m2.grid_global_offset}"

        rho_rc = m1[io.Mesh_Record_Component.SCALAR]
        rho2_rc = m2[io.Mesh_Record_Component.SCALAR]

        u1 = rho_rc.unit_SI
        u2 = rho2_rc.unit_SI
        assert np.isclose(u1, u2, rtol=1e-12, atol=0.0), (
            f"unit_SI mismatch: {u1} vs {u2}"
        )

        rho = rho_rc.load_chunk()
        rho2 = rho2_rc.load_chunk()
        series.flush()
        series2.flush()

        # Convert to SI units
        rho = rho * u1
        rho2 = rho2 * u2

        # Shape & finiteness checks
        assert rho.shape == rho2.shape, f"Shape mismatch: {rho.shape} vs {rho2.shape}"
        assert np.all(np.isfinite(rho)), f"{key} contains NaN/Inf at step {step}"
        assert np.all(np.isfinite(rho2)), f"{key2} contains NaN/Inf at step {step}"

            
    finally:
        series.close()
        series2.close()


if __name__ == "__main__":
    test_custom_rho_deposit()