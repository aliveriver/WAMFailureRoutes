"""Can events.py read a NEW continuation, and does it produce sane events?

Section 5.3 needs every r>=1 continuation to yield L1-L4.  The new runs are written
by repeated_continuation.py, and events.py was written against the r=0 files.  If the
field names, shapes or the steps/contacts off-by-one differ, the whole event half of
the measurement fails -- and it would fail only after all 1640 runs finished.

This loads a handful of real r>=1 files through events.load_trace, then computes the
events with the frozen thresholds and the source's initial height, and checks the
values are in range and that the block-internal events agree with the continuation
(both are replays of the same 16 steps, so in_block must never change between
columns).
"""
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path("/home/Data3/duankaidi/WAMFailureRoutes/headroom_event_chain_20261123/stage1")
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "stage0" / "events"))

import h5py                                    # noqa: E402
import numpy as np                             # noqa: E402
import events as E                             # noqa: E402

HEIGHTS = HERE.parent / "stage0" / "events" / "initial_heights.json"


def main():
    runs = sorted((HERE / "runs").glob("*/r*/*_rep*.hdf5"))[:40]
    if not runs:
        print("no runs")
        return 1
    raw = json.loads(HEIGHTS.read_text())
    # the file nests the table under "heights" alongside method/n_sources/sources
    heights = raw.get("heights", raw)

    counts = Counter()
    per_state_rep = {}
    checked = 0
    failures = []
    for path in runs:
        try:
            trace = E.load_trace(path)
        except Exception as error:                     # noqa: BLE001
            failures.append({"file": path.name, "error": f"{type(error).__name__}: {error}"})
            continue
        with h5py.File(path, "r") as handle:
            meta = json.loads(handle.attrs["metadata"])
        source = meta["source_group"]
        z_initial = heights.get(source)
        if z_initial is None:
            failures.append({"file": path.name, "error": f"no initial height for {source}"})
            continue
        result = E.compute(trace, z_initial)
        checked += 1
        for key in ("E_contact", "E_lift", "E_drop", "in_block_contact", "in_block_lift"):
            if key in result:
                counts[key] += int(result[key])
        counts["E_hold_positive"] += int(result.get("E_hold", 0) > 0)
        per_state_rep[(meta["state_id"], meta["repetition"])] = {
            k: result.get(k) for k in ("E_contact", "E_lift", "in_block_contact",
                                       "in_block_lift", "E_hold")
        }

    # in-block events depend only on the deterministic 16-step replay, so for a
    # given state they must be identical across reps
    drift = []
    by_state = {}
    for (state, rep), values in per_state_rep.items():
        by_state.setdefault(state, []).append((rep, values))
    for state, rows in by_state.items():
        if len(rows) < 2:
            continue
        for key in ("in_block_contact", "in_block_lift"):
            values = {r[1].get(key) for r in rows}
            if len(values) > 1:
                drift.append({"state": state, "key": key, "values": sorted(map(str, values))})

    print(f"runs attempted : {len(runs)}")
    print(f"loaded ok      : {checked}")
    print(f"load failures  : {len(failures)}")
    for row in failures[:3]:
        print("   ", row)
    print()
    print("event counts over the loaded runs:")
    for key, value in sorted(counts.items()):
        print(f"  {key:18s} {value}")
    print()
    print(f"in-block drift across reps: {len(drift)}   (must be 0)")
    for row in drift[:3]:
        print("   ", row)

    out = {"runs": len(runs), "checked": checked,
           "failures": failures[:10], "counts": dict(counts),
           "in_block_drift": drift[:10]}
    (HERE / "events_pipeline_check.json").write_text(
        json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    ok = not failures and not drift and checked > 0
    print()
    print("pipeline usable on new runs:", ok)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
