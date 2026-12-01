"""Fill in the pilot states that were skipped because their action blocks were missing.

The first pilot pass only had the 120 M-layer blocks on disk, so 12 of the 20
pilot states (4 F + 8 S) failed with FileNotFoundError and wrote nothing.  The
blocks now exist for all 280 candidates; this script re-runs exactly the missing
cells for r = 1..3, which is idempotent because repeated_continuation.py skips
any run whose output file already exists.

  bash launch.sh 1 headroom_pilot2 pilot_fill.py
"""
import json
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROTOCOL = json.loads((HERE / "protocol.json").read_text())
MANIFEST = HERE.parent / "stage0/candidates.json"


def main():
    requested = set(json.loads((HERE / "states_stage1b.json").read_text()))
    done = {p.parents[1].name for p in (HERE / "runs").glob("*/r*/*.hdf5")}
    missing = sorted(requested - done)
    print("pilot states:", len(requested), "already complete:", len(done & requested),
          "missing:", len(missing))
    if not missing:
        print("nothing to fill")
        return
    states_file = HERE / "states_stage1b_fill.json"
    states_file.write_text(json.dumps(missing))
    log = []
    for repetition in (1, 2, 3):
        started = time.time()
        command = [sys.executable, "-B", str(HERE / "repeated_continuation.py"),
                   "--out", str(HERE), "--states", str(states_file),
                   "--r", str(repetition), "--manifest", str(MANIFEST)]
        result = subprocess.run(command, capture_output=True, text=True,
                                encoding="utf-8", errors="replace")
        errors = sum(1 for line in result.stdout.splitlines() if '"error"' in line)
        log.append({"r": repetition, "returncode": result.returncode,
                    "seconds": time.time() - started, "errors": errors,
                    "stderr": result.stderr[-1500:]})
        print(f"r={repetition} rc={result.returncode} {time.time() - started:.0f}s errors={errors}")
        if result.returncode != 0:
            print(result.stderr[-1500:])
            break
    (HERE / "pilot_fill.json").write_text(json.dumps(log, indent=1))


if __name__ == "__main__":
    main()
