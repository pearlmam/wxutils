#!/usr/bin/env python3
import json
from pathlib import Path
import numpy as np
import openpmd_api as opmd


def eval_expr(expr, x, z):
    expr = expr.replace("^", "**")
    ns = {
        "x": x,
        "z": z,
        "abs": np.abs,
        "sqrt": np.sqrt,
        "sin": np.sin,
        "cos": np.cos,
        "tan": np.tan,
        "exp": np.exp,
        "log": np.log,
        "min": np.minimum,
        "max": np.maximum,
        "pi": np.pi,
    }
    return eval(expr, {"__builtins__": {}}, ns)


def expected_normal(expr, x, z, eps=1e-7):
    dfdx = (eval_expr(expr, x + eps, z) - eval_expr(expr, x - eps, z)) / (2.0 * eps)
    dfdz = (eval_expr(expr, x, z + eps) - eval_expr(expr, x, z - eps)) / (2.0 * eps)
    mag = np.sqrt(dfdx**2 + dfdz**2)
    mag = np.where(mag > 0.0, mag, 1.0)
    return -dfdx / mag, -dfdz / mag


def main():
    with open('pywarpx_used_inputs.json', 'r', encoding='utf-8') as f:
        data = json.load(f)
        expression = data["sink_fn"]
        species = data["species"]
        tol = 1e-6
        
    diag_dir = Path("./diags/sink/")
    series_pattern = str(diag_dir / "openpmd_%06T.bp5")

    # -----------------------------
    # Read openPMD series
    # -----------------------------
    series = opmd.Series(series_pattern, opmd.Access.read_only)
    print(f"Expression : {expression}")
    print(f"Series     : {series_pattern}")
    print(f"Iterations : {len(series.iterations)}\n")

    if len(series.iterations) == 0:
        series.close()
        raise RuntimeError(f"No iterations found in {series_pattern}")

    keys = (
        "x", "z", "ux", "uy", "uz", "w",
        "nx", "nz",
        "stepScraped", "deltaTimeScraped", "timeScraped",
    )
    all_data = {k: [] for k in keys}

    for step in series.iterations:
        it = series.iterations[step]
        if species not in it.particles:
            continue

        p = it.particles[species]
        chunks = {
            "x": p["position"]["x"].load_chunk(),
            "z": p["position"]["z"].load_chunk(),
            "ux": p["momentum"]["x"].load_chunk(),
            "uy": p["momentum"]["y"].load_chunk(),
            "uz": p["momentum"]["z"].load_chunk(),
            "w": p["weighting"][opmd.Mesh_Record_Component.SCALAR].load_chunk(),
            "nx": p["normal"]["x"].load_chunk(),
            "nz": p["normal"]["z"].load_chunk(),
            "stepScraped": p["stepScraped"][opmd.Mesh_Record_Component.SCALAR].load_chunk(),
            "deltaTimeScraped": p["deltaTimeScraped"][opmd.Mesh_Record_Component.SCALAR].load_chunk(),
            "timeScraped": p["timeScraped"][opmd.Mesh_Record_Component.SCALAR].load_chunk(),
        }
        series.flush()

        for k, v in chunks.items():
            all_data[k].append(v)

        print(f"Step {step:6d} | t = {it.time:.4e} s | N = {len(chunks['x'])}")

    series.close()

    data = {k: np.concatenate(v) if v else np.array([]) for k, v in all_data.items()}
    n_got = len(data["x"])

    if n_got == 0:
        raise AssertionError(f"No scraped particles found for species '{species}'!")

    # Sort deterministically by (stepScraped, ux)
    order = np.lexsort((data["ux"], data["stepScraped"]))
    for k in data:
        data[k] = data[k][order]

    # -----------------------------
    # Validate boundary & normals
    # -----------------------------
    f_hit = eval_expr(expression, data["x"], data["z"])
    exp_nx, exp_nz = expected_normal(expression, data["x"], data["z"])
    n_mag = np.sqrt(data["nx"] ** 2 + data["nz"] ** 2)

    f_err = np.max(np.abs(f_hit))
    nx_err = np.max(np.abs(data["nx"] - exp_nx))
    nz_err = np.max(np.abs(data["nz"] - exp_nz))
    mag_err = np.max(np.abs(n_mag - 1.0))

    print("\n--- Summary Across All Iterations ---")
    print(f"Total scraped macro-particles : {n_got}")
    print(f"Total weight                  : {data['w'].sum():.4e}")
    print(f"x  range                      : [{data['x'].min():.4e}, {data['x'].max():.4e}]")
    print(f"z  range                      : [{data['z'].min():.4e}, {data['z'].max():.4e}]")
    print(f"deltaTimeScraped range        : [{data['deltaTimeScraped'].min():.4e}, {data['deltaTimeScraped'].max():.4e}]")
    print(f"timeScraped range             : [{data['timeScraped'].min():.4e}, {data['timeScraped'].max():.4e}]")

    print("\n--- Accuracy Checks ---")
    checks = [
        ("|f(x_hit, z_hit)|", f_err),
        ("|nx - exp_nx|", nx_err),
        ("|nz - exp_nz|", nz_err),
        ("||n| - 1.0|", mag_err),
    ]
    all_passed = True
    for label, err in checks:
        passed = err <= tol
        if not passed:
            all_passed = False
        print(f"{label:<20} max_err = {err:.3e}  [{'PASS' if passed else 'FAIL'}]")

    print("\n--- First 5 Scraped Particles ---")
    print(f"{'step':>6} {'x':>11} {'z':>11} {'nx':>8} {'nz':>8} {'exp_nx':>8} {'exp_nz':>8} {'f(x,z)':>11} {'dt_scr':>11}")
    for i in range(min(5, n_got)):
        print(
            f"{int(data['stepScraped'][i]):6d} "
            f"{data['x'][i]:11.4e} {data['z'][i]:11.4e} "
            f"{data['nx'][i]:8.4f} {data['nz'][i]:8.4f} "
            f"{exp_nx[i]:8.4f} {exp_nz[i]:8.4f} "
            f"{f_hit[i]:11.3e} {data['deltaTimeScraped'][i]:11.3e}"
        )

    print("\nOverall:", "ALL CHECKS PASSED" if all_passed else "SOME CHECKS FAILED")
    if not all_passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()