import json
import shutil
import subprocess
import sys
from pathlib import Path
import pytest

TESTS_DIR = Path(__file__).parent


def discover_cases():
    cases = []
    for subdir in sorted(TESTS_DIR.iterdir()):
        if not subdir.is_dir() or subdir.name.startswith((".", "__")):
            continue

        cases_file = subdir / "cases.json"
        if cases_file.exists():
            entries = json.loads(cases_file.read_text())
            for entry in entries:
                case_id = f"{subdir.name}[{entry['id']}]"

                input_script = entry["input"]
                if not (subdir / input_script).exists():
                    raise FileNotFoundError(
                        f"Missing input script for {case_id}: {subdir / input_script}"
                    )

                analysis_script = entry.get("analysis")
                if analysis_script is not None and not (subdir / analysis_script).exists():
                    raise FileNotFoundError(
                        f"Missing analysis script for {case_id}: {subdir / analysis_script}"
                    )

                args = entry.get("args", [])
                cases.append(
                    pytest.param(
                        subdir.name, input_script, analysis_script, args, id=case_id
                    )
                )
        else:
            input_matches = [
                p for p in sorted(subdir.glob("*.py"))
                if "test" in p.stem.lower() and p.name != "analysis.py"
            ]
            if not input_matches:
                continue

            analysis_script = "analysis.py" if (subdir / "analysis.py").exists() else None

            for inp in input_matches:
                case_id = f"{subdir.name}-{inp.stem}"
                cases.append(
                    pytest.param(
                        subdir.name, inp.name, analysis_script, [], id=case_id
                    )
                )
    return cases

@pytest.mark.warpx
@pytest.mark.parametrize(
    "case_name, input_script, analysis_script, cli_args",
    discover_cases(),
)
def test_warpx_example(tmp_path, case_name, input_script, analysis_script, cli_args, request):
    case_dir = TESTS_DIR / case_name
    safe_id = request.node.callspec.id.replace("[", "_").replace("]", "")
    run_dir = tmp_path / safe_id
    shutil.copytree(case_dir, run_dir)

    sim_result = subprocess.run(
        [sys.executable, input_script, *cli_args],
        cwd=run_dir,
        capture_output=True,
        text=True,
    )
    assert sim_result.returncode == 0, (
        f"Simulation failed for {request.node.callspec.id}:\n"
        f"STDOUT:\n{sim_result.stdout}\nSTDERR:\n{sim_result.stderr}"
    )

    if analysis_script:
        analysis_result = subprocess.run(
            [sys.executable, analysis_script],
            cwd=run_dir,
            capture_output=True,
            text=True,
        )
        assert analysis_result.returncode == 0, (
            f"Analysis failed for {request.node.callspec.id}:\n"
            f"STDOUT:\n{analysis_result.stdout}\nSTDERR:\n{analysis_result.stderr}"
        )