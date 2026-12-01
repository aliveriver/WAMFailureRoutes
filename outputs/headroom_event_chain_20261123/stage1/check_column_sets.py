"""Which columns does each ONE state actually have, and what should K be?

build() sets columns_n to the largest column index present for every state, taking the
intersection over all states.  With r1-r3 covering only 20 states and r4-r7 covering 70, the
answer depends entirely on whether those 20 are a SUBSET of the 70 -- if they are, every state
has columns 4-7 and the intersection is {4,5,6,7} plus whatever 1-3 the pilot states also have,
so K could be 7; if they are not, some state lacks columns 1-3 and K collapses to 4.

The reported columns_used is 6, which neither of those predicts, so one of my assumptions is
wrong.  This prints the actual per-state column sets for a few states in each situation instead
of reasoning about it.
"""
import json
from collections import Counter
from pathlib import Path

RUNS = Path("/home/Data3/duankaidi/WAMFailureRoutes/headroom_event_chain_20261123/stage1/runs")
STAGE1 = RUNS.parent


def main():
    protocol = json.loads((STAGE1 / "protocol.json").read_text())
    final = json.loads((STAGE1 / "protocol_final.json").read_text())["configuration"]
    m_states = protocol["order"]["M"][: final["n_M"]]
    f_states = protocol["order"]["F"][: final["n_F"]]
    s_states = protocol["order"]["S"][: final["n_S"]]
    print(f"protocol sample: M {len(m_states)}, F {len(f_states)}, S {len(s_states)}")

    per_state = {}
    for state_dir in RUNS.iterdir():
        if not state_dir.is_dir():
            continue
        cols = set()
        for col_dir in state_dir.iterdir():
            if col_dir.is_dir() and col_dir.name.startswith("r"):
                if any(not p.name.endswith(".partial.hdf5") for p in col_dir.glob("*.hdf5")):
                    cols.add(int(col_dir.name[1:]))
        if cols:
            per_state[state_dir.name] = cols

    print(f"states with any data on disk: {len(per_state)}")
    print()
    signature = Counter(tuple(sorted(v)) for v in per_state.values())
    print("distinct column-sets across states:")
    for sig, n in sorted(signature.items(), key=lambda kv: -kv[1]):
        print(f"  columns {sig}: {n} states")
    print()

    # the intersection the analysis takes
    common = set.intersection(*per_state.values()) if per_state else set()
    print(f"intersection over ALL states with data: {sorted(common)}")
    print(f"largest index in that intersection: {max(common) if common else None}")
    print()

    # what it would be if only the four-layer sample were considered
    sample = set(m_states) | set(f_states) | set(s_states)
    in_sample = {k: v for k, v in per_state.items() if k in sample}
    print(f"of those, {len(in_sample)} are in the protocol sample "
          f"({len(sample - set(per_state))} sampled states have no data at all)")
    if in_sample:
        common_s = set.intersection(*in_sample.values())
        print(f"intersection over the sample: {sorted(common_s)}  -> K would be "
              f"{max(common_s) if common_s else None}")
    print()
    print("This settles whether columns_used = 6 is consistent with the files.  If the")
    print("intersection here disagrees with results.json, build() is reading a different set")
    print("of files than this script is.")

    out = {"states_on_disk": len(per_state),
           "signatures": {"|".join(map(str, k)): v for k, v in signature.items()},
           "intersection_all": sorted(common),
           "intersection_sample": sorted(common_s) if in_sample else []}
    (STAGE1 / "column_sets.json").write_text(
        json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
