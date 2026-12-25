import shutil
import subprocess
import sys
from pathlib import Path
import pytest

TESTS_DIR = Path(__file__).parent


def discover_cases():
    """Find subdirectories in examples/Tests/ containing a runnable input script."""
    cases = []
    for subdir in sorted(TESTS_DIR.iterdir()):
        if not subdir.is_dir() or subdir.name.startswith((".", "__")):
            continue

        # Look for an analysis script (e.g. analysis.py, analysis_sey.py)
        analysis_matches = sorted(subdir.glob("analysis*.py"))
        analysis_script = analysis_matches[0].name if analysis_matches else None

        # Look for a PICMI/WarpX input script (adjust patterns to match your naming)
        input_matches = [
            p for p in sorted(subdir.glob("*.py"))
            if p.name != analysis_script
            and (p.name.startswith("inputs") or p.name.startswith("test_"))
        ]
        if not input_matches:
            continue

        cases.append((subdir.name, input_matches[0].name, analysis_script))
    return cases


@pytest.mark.warpx
@pytest.mark.parametrize(
    "case_name, input_script, analysis_script",
    discover_cases(),
    ids=lambda val: val if isinstance(val, str) else "",
)
def test_warpx_example(tmp_path, case_name, input_script, analysis_script):
    case_dir = TESTS_DIR / case_name
    run_dir = tmp_path / case_name
    shutil.copytree(case_dir, run_dir)

    # 1. Run the PICMI simulation script in its own clean subprocess
    sim_result = subprocess.run(
        [sys.executable, input_script],
        cwd=run_dir,
        capture_output=True,
        text=True,
    )
    assert sim_result.returncode == 0, (
        f"Simulation failed for {case_name}/{input_script}:\n"
        f"STDOUT:\n{sim_result.stdout}\nSTDERR:\n{sim_result.stderr}"
    )

    # 2. Run the analysis script if one exists in the folder
    if analysis_script:
        analysis_result = subprocess.run(
            [sys.executable, analysis_script],
            cwd=run_dir,
            capture_output=True,
            text=True,
        )
        assert analysis_result.returncode == 0, (
            f"Analysis failed for {case_name}/{analysis_script}:\n"
            f"STDOUT:\n{analysis_result.stdout}\nSTDERR:\n{analysis_result.stderr}"
        )