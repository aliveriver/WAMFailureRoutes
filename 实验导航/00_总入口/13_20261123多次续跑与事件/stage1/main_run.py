"""Stage 1 main measurement: run every r in the frozen final configuration.

Reads protocol_final.json (K=8, n_M=30, n_F=8, n_S=32), builds the state list
from the frozen sampling order, and runs each column once.  Idempotent: any
continuation already on disk is skipped by repeated_continuation.py.

  bash launch.sh 1 headroom_main1 main_run.py --repeats 4,5,6,7,8
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROTOCOL = json.loads((HERE / "protocol.json").read_text())
FINAL = json.loads((HERE / "protocol_final.json").read_text())
MANIFEST = HERE.parent / "stage0/candidates.json"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeats", default="1,2,3,4,5,6,7,8")
    args = parser.parse_args()
    config = FINAL["configuration"]
    states = []
    for layer, key in (("M", "n_M"), ("F", "n_F"), ("S", "n_S")):
        states.extend(PROTOCOL["order"][layer][:config[key]])
    states = sorted(set(states))
    states_file = HERE / "states_main.json"
    states_file.write_text(json.dumps(states))
    existing = {p.parent.name for p in (HERE / "runs").glob("*/r*/*.hdf5")}
    print(json.dumps({"states": len(states), "K": config["K"],
                      "repeats": args.repeats,
                      "existing_run_dirs": len(existing),
                      "expected_runs": len(states) * 4 * config["K"]}, indent=1))

    log_path = HERE / "main_runs.json"
    log = json.loads(log_path.read_text()) if log_path.exists() else []
    for repetition in [int(x) for x in args.repeats.split(",")]:
        started = time.time()
        command = [sys.executable, "-B", str(HERE / "repeated_continuation.py"),
                   "--out", str(HERE), "--states", str(states_file),
                   "--r", str(repetition), "--manifest", str(MANIFEST)]
        result = subprocess.run(command, capture_output=True, text=True,
                                encoding="utf-8", errors="replace")
        errors = sum(1 for line in result.stdout.splitlines() if '"error"' in line)
        done = sum(1 for line in result.stdout.splitlines() if '"skipped": false' in line)
        entry = {"r": repetition, "returncode": result.returncode,
                 "seconds": time.time() - started, "completed": done, "errors": errors,
                 "stderr": result.stderr[-1200:]}
        log.append(entry)
        print(json.dumps({k: entry[k] for k in ("r", "returncode", "completed", "errors",
                                                "seconds")}), flush=True)
        log_path.write_text(json.dumps(log, indent=1))
        if result.returncode != 0:
            print(result.stderr[-1200:])
            break


if __name__ == "__main__":
    main()
