"""Stage 1b pilot: M[:8] + F[:4] + S[:8], r = 1..3.

Runs whatever is not already on disk (the r=0 / r=1 / r=2 files from stage 1a
count), then reports timing and a first look at the variance components.

  bash launch.sh 1 headroom_pilot pilot.py
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import analysis as A  # noqa: E402

PROTOCOL = json.loads((HERE / "protocol.json").read_text())
MANIFEST = HERE.parent / "stage0/candidates.json"
STAGE1 = HERE


def layering():
    index = json.loads(MANIFEST.read_text())
    by_state = {}
    for row in index:
        by_state.setdefault(row["state_id"], []).append(row)
    labels = {}
    for state_id, rows in by_state.items():
        k = sum(1 for r in rows if r["success"])
        labels[state_id] = "F" if k == 0 else ("S" if k == 4 else "M")
    return by_state, labels


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeats", default="1,2,3")
    args = parser.parse_args()
    repeats = [int(x) for x in args.repeats.split(",")]

    _, labels = layering()
    wanted = {}
    for layer, count in (("M", 8), ("F", 4), ("S", 8)):
        for state_id in PROTOCOL["order"][layer][:count]:
            wanted[state_id] = layer
    states_file = STAGE1 / "states_stage1b.json"
    states_file.write_text(json.dumps(sorted(wanted)))

    existing = {p.parent.name for p in (STAGE1 / "runs").glob("*/r*/*.hdf5")}
    print("pilot states:", len(wanted),
          {layer: sum(1 for v in wanted.values() if v == layer) for layer in "MFS"})
    print("existing run dirs:", len(existing))

    log = []
    for repetition in repeats:
        started = time.time()
        command = [sys.executable, "-B", str(STAGE1 / "repeated_continuation.py"),
                   "--out", str(STAGE1), "--states", str(states_file),
                   "--r", str(repetition), "--manifest", str(MANIFEST)]
        result = subprocess.run(command, capture_output=True, text=True,
                                encoding="utf-8", errors="replace")
        log.append({"r": repetition, "returncode": result.returncode,
                    "seconds": time.time() - started,
                    "tail": result.stdout[-2000:], "stderr": result.stderr[-2000:]})
        print(f"r={repetition} rc={result.returncode} {time.time() - started:.0f}s")
        if result.returncode != 0:
            print(result.stderr[-2000:])
            break
    (STAGE1 / "pilot_runs.json").write_text(json.dumps(log, indent=1))


if __name__ == "__main__":
    main()
