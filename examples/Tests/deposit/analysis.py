# -*- coding: utf-8 -*-
import numpy as np
import openpmd_api as io


def test_custom_rho_deposit(
    diag1_path="diags/diag1/openpmd_%T.bp5",
    diag2_path="diags/diag2/openpmd_%T.bp5",
    key="rho",
    key2="custom_rho_he_ions",
    rtol=1e-12,
    atol=1e-12,
    check_all_iterations=False,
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

        target_iters = iters1 if check_all_iterations else [iters1[-1]]

        for step in target_iters:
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

            # Diff breakdown
            diff = rho - rho2
            abs_diff = np.abs(diff)
            max_abs_diff = float(abs_diff.max())
            max_loc = tuple(int(i) for i in np.unravel_index(np.argmax(abs_diff), abs_diff.shape))
            norm_rho = float(np.linalg.norm(rho))
            rel_diff = float(np.linalg.norm(diff) / norm_rho) if norm_rho != 0 else np.nan

            diff_int = diff[1:-1, 1:-1]
            rho_int = rho[1:-1, 1:-1]
            max_abs_int = float(np.max(np.abs(diff_int)))
            norm_int = float(np.linalg.norm(rho_int))
            rel_int = float(np.linalg.norm(diff_int) / norm_int) if norm_int != 0 else np.nan

            edge_z0 = float(np.max(abs_diff[0, 1:-1]))
            edge_z1 = float(np.max(abs_diff[-1, 1:-1]))
            edge_x0 = float(np.max(abs_diff[:, 0]))
            edge_x1 = float(np.max(abs_diff[:, -1]))

            sum1 = float(np.sum(rho))
            sum2 = float(np.sum(rho2))
            
            print(f"\n=== Step {step} ===")
            print(f"axis_labels: {axis_labels1}, shape: {rho.shape}")
            print(f"min/max {key}:  {rho.min():.3e} / {rho.max():.3e} | sum={sum1:.6e}")
            print(f"min/max {key2}: {rho2.min():.3e} / {rho2.max():.3e} | sum={sum2:.6e}")
            print(f"Full domain:    max|diff|={max_abs_diff:.3e} @ {max_loc}, L2_rel={rel_diff:.3e}")
            print(f"Interior only:  max|diff|={max_abs_int:.3e}, L2_rel={rel_int:.3e}")
            print(
                f"Edges:          {axis_labels1[0]}=0: {edge_z0:.3e}, "
                f"{axis_labels1[0]}=-1: {edge_z1:.3e}, "
                f"{axis_labels1[1]}=0: {edge_x0:.3e}, "
                f"{axis_labels1[1]}=-1: {edge_x1:.3e}"
            )

            # Assertions (specific regions first for clear diagnostics)
            assert np.allclose(rho_int, rho2[1:-1, 1:-1], rtol=rtol, atol=atol), (
                f"Interior mismatch at step {step}: max|diff|={max_abs_int:.3e}"
            )
            assert np.allclose(rho[0, 1:-1], rho2[0, 1:-1], rtol=rtol, atol=atol), (
                f"Periodic edge {axis_labels1[0]}=0 mismatch at step {step}: max|diff|={edge_z0:.3e}"
            )
            assert np.allclose(rho[-1, 1:-1], rho2[-1, 1:-1], rtol=rtol, atol=atol), (
                f"Periodic edge {axis_labels1[0]}=-1 mismatch at step {step}: max|diff|={edge_z1:.3e}"
            )
            assert np.allclose(rho[:, 0], rho2[:, 0], rtol=rtol, atol=atol), (
                f"Boundary edge {axis_labels1[1]}=0 mismatch at step {step}: max|diff|={edge_x0:.3e}"
            )
            assert np.allclose(rho[:, -1], rho2[:, -1], rtol=rtol, atol=atol), (
                f"Boundary edge {axis_labels1[1]}=-1 mismatch at step {step}: max|diff|={edge_x1:.3e}"
            )
            assert np.isclose(sum1, sum2, rtol=rtol, atol=atol), (
                f"Total charge sum mismatch at step {step}: {sum1:.6e} vs {sum2:.6e}"
            )
            assert np.allclose(rho, rho2, rtol=rtol, atol=atol), (
                f"Full domain mismatch at step {step}: max|diff|={max_abs_diff:.3e} @ {max_loc}"
            )

        print(f"\nPASS: {key2} matches {key} across {len(target_iters)} iteration(s).")
    finally:
        series.close()
        series2.close()


if __name__ == "__main__":
    test_custom_rho_deposit(check_all_iterations=False)