"""Run the parameterized default K_c=4 chain in a disposable server directory."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

from verify_stage1 import read, sha
from common import write_json

SOURCES = ("analysis.py", "run_analysis.py", "gate.py", "make_report.py", "missing_cells.py",
           "validate_stage1_complete.py")
ARTIFACTS = ("results.json", "gate.json", "report.md")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chain", required=True, type=Path)
    parser.add_argument("--sources", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    chain = args.chain.resolve()
    stage1 = chain / "stage1"
    stage0 = chain / "stage0"
    reference = read(args.out.parent / "stage1_validation.json")
    if reference["status"] != "pass" or args.out.parent.resolve() != chain / "stage2":
        raise ValueError("regression requires a verified Stage 1 and Stage 2 evidence directory")
    before = {name: sha(stage1 / name) for name in ARTIFACTS}
    if any(digest != reference["hashes"][f"stage1/{name}"] for name, digest in before.items()):
        raise ValueError("formal Stage 1 artifacts changed after precheck")
    start = time.monotonic()
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "MUJOCO_EGL_DEVICE_ID": "-1",
           "PYTHONIOENCODING": "utf-8", "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    with tempfile.TemporaryDirectory(prefix="headroom-stage1-kc4-") as temporary:
        work = Path(temporary)
        scripts = work / "stage1"
        scripts.mkdir()
        (work / "stage0").symlink_to(stage0, target_is_directory=True)
        for name in SOURCES:
            shutil.copyfile(args.sources / name, scripts / name)
        for name in ("protocol.json", "protocol_final.json"):
            shutil.copyfile(stage1 / name, scripts / name)
        flags = ["--root", stage1, "--protocol", scripts / "protocol.json", "--manifest", stage0 / "candidates.json",
                 "--heights", stage0 / "events/initial_heights.json"]
        commands = [("run_analysis.py", [*flags, "--inblock", stage0 / "events/events_r0.csv", "--out", work / "results.json"]),
                    ("gate.py", [*flags, "--results", work / "results.json", "--out", work / "gate.json"]),
                    ("make_report.py", ["--results", work / "results.json", "--gate", work / "gate.json", "--out", work / "report.md"])]
        results = {}
        for script, command in commands:
            subprocess.run([sys.executable, "-B", scripts / script, *command], check=True, cwd=work, env=env)
        for name, expected in before.items():
            actual = sha(work / name)
            unchanged = sha(stage1 / name) == expected
            results[name] = {"reference_sha256": expected, "recomputed_sha256": actual,
                             "reference_unmodified": unchanged,
                             "byte_equal": unchanged and (stage1 / name).read_bytes() == (work / name).read_bytes()}
            if not results[name]["byte_equal"]:
                shutil.copyfile(work / name, args.out.parent / f"regression_mismatch_{name}")
        passed = all(result["byte_equal"] for result in results.values())
        write_json(args.out, {"pass": passed, "candidate_count": 4, "runs": 2240, "temporary_directory": temporary,
                              "wall_seconds": time.monotonic() - start, "files": results,
                              "scripts_sha256": {name: sha(scripts / name) for name in SOURCES}})
        return 0 if passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
