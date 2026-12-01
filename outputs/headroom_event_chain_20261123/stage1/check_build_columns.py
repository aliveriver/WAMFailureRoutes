"""Why did build() settle on K=6 when the intersection of column sets is {4,5,6,7}?

check_column_sets.py measured the actual column sets from the runs tree:

    (4,5,6,7)              41 states
    (1,2,3,4,5,6,7)        15 states
    (4,5,6,7,8)             9 states
    (1,2,3,4,5,6,7,8)       5 states

whose intersection is {4,5,6,7}, so the largest column present for every state is 7.  Yet
results.json reports columns_used = 6.  One of the two is wrong, and the difference is not
cosmetic: K enters sigma_c^2 = (...)/K, sigma_r^2 = MS_r, the delta-rho paired test and the
whole ICC scale, so a report built on K=6 while the data supports K=7 understates the evidence.

The suspicion is that build() intersects over the states in the DESIGN, and the design only
carries states that appear in the columns table -- which is populated from files whose labels it
recognises.  If one state's r=7 files are present but its r=7 EVENTS are missing (or its label
extraction failed), that state drops out of the r=7 column even though the HDF5 exists.

This recomputes the intersection the way build() does -- from the label columns it can actually
read -- rather than from directory names, and reports which states are responsible for the
shortfall.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path("/home/Data3/duankaidi/WAMFailureRoutes/headroom_event_chain_20261123/stage1")
sys.path.insert(0, str(HERE))
import run_analysis as R  # noqa: E402

MANIFEST = ("/home/Data3/duankaidi/WAMFailureRoutes/libero_spatial_action_consequence_20261116"
            "/revision_20261118/delivery_20261119/final_audit/candidates.json")


def main():
    protocol = json.loads((HERE / "protocol.json").read_text())
    design, info = R.build(HERE, protocol, MANIFEST,
                           str(HERE.parent / "stage0" / "events" / "initial_heights.json"))
    print(f"build() reports columns_used={info['columns_used']} "
          f"columns_seen={info['columns_seen']} states={info['states']}")
    print()

    per_state = defaultdict(set)
    for (state_id, _cand, j) in design["columns"]["success"]:
        per_state[state_id].add(j)

    counts = defaultdict(int)
    for s, cols in per_state.items():
        for j in cols:
            counts[j] += 1
    n_states = len(per_state)
    print(f"states in the design: {n_states}")
    print(f"{'column':>7s} {'states with it':>15s} {'missing':>8s}")
    for j in sorted(counts):
        print(f"{j:>7d} {counts[j]:15d} {n_states - counts[j]:8d}")
    print()

    common = set.intersection(*per_state.values()) if per_state else set()
    print(f"intersection over design states: {sorted(common)}")
    print(f"max of that: {max(common) if common else None}")
    print()

    # who is missing the highest column?
    top = max(counts)
    missing_top = sorted(s for s, cols in per_state.items() if top not in cols)
    if missing_top:
        print(f"{len(missing_top)} design states lack column {top}:")
        for s in missing_top[:10]:
            print(f"  {s}  has {sorted(per_state[s])}")
        print()
        print("So the shortfall is real at the LABEL level even though the HDF5 exists on disk:")
        print("the file is present but did not contribute a readable label for that column.")
    else:
        print(f"every design state has column {top}, so columns_used should be {top}")

    out = {"columns_used": info["columns_used"], "columns_seen": info["columns_seen"],
           "design_states": n_states,
           "per_column_counts": {str(j): counts[j] for j in sorted(counts)},
           "intersection": sorted(common),
           "states_missing_top": missing_top[:20]}
    (HERE / "build_columns_diag.json").write_text(
        json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
