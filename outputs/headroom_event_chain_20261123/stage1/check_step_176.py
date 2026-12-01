"""Why is decision_step=176 absent from the runs, and does it matter?

baseline.json records 3 states at decision_step=176 (all layers), yet the horizon
check found no run at 176.  Two explanations are possible and they mean different
things:
  (a) all three 176-states belong to a layer whose sample size is smaller than their
      position in the order, so they were never selected -- normal truncation;
  (b) a whole decision_step was skipped by the selection code -- a bug.

This resolves which by looking at the frozen layer membership and order.
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

MANIFEST = Path("/home/Data3/duankaidi/WAMFailureRoutes/libero_spatial_action_consequence_20261116"
                "/revision_20261118/delivery_20261119/final_audit/candidates.json")
HERE = Path("/home/Data3/duankaidi/WAMFailureRoutes/headroom_event_chain_20261123/stage1")


def main():
    if not MANIFEST.exists():
        print(f"manifest not found at {MANIFEST}")
        return 1
    index = json.loads(MANIFEST.read_text())
    by_state = defaultdict(list)
    for row in index:
        by_state[row["state_id"]].append(row)

    protocol = json.loads((HERE / "protocol.json").read_text())
    final = json.loads((HERE / "protocol_final.json").read_text())["configuration"]
    n_h = {"M": final["n_M"], "F": final["n_F"], "S": final["n_S"]}

    layer_of, step_of = {}, {}
    for state, rows in by_state.items():
        k = sum(1 for r in rows if r["success"])
        layer_of[state] = "S" if k == len(rows) else ("F" if k == 0 else "M")
        step_of[state] = rows[0]["decision_step"]

    at176 = [s for s in by_state if step_of[s] == 176]
    print(f"states at decision_step=176 in the index: {len(at176)}")
    for s in at176:
        layer = layer_of[s]
        order = protocol["order"][layer]
        rank = order.index(s) if s in order else None
        print(f"  {s[:22]}  layer={layer}  rank_in_layer={rank}  n_h={n_h[layer]}  "
              f"selected={'yes' if rank is not None and rank < n_h[layer] else 'no'}")

    print()
    print("selected states per decision_step, by layer:")
    selected_steps = Counter()
    for layer in ("M", "F", "S"):
        counts = Counter()
        for s in protocol["order"][layer][:n_h[layer]]:
            counts[step_of[s]] += 1
            selected_steps[step_of[s]] += 1
        print(f"  {layer}: {dict(sorted(counts.items()))}")

    print()
    print("all steps present in the index but absent from the selection:",
          sorted(set(step_of.values()) - set(selected_steps)))
    print()
    print("decision_step is not part of the sampling design -- section 5.1 orders by")
    print("hash, so a step can legitimately be missing from a truncated layer sample.")
    out = {"at_176": [{"state": s, "layer": layer_of[s],
                       "rank": (protocol["order"][layer_of[s]].index(s)
                                if s in protocol["order"][layer_of[s]] else None)}
                      for s in at176],
           "selected_steps_by_layer": {l: dict(sorted(Counter(
               step_of[s] for s in protocol["order"][l][:n_h[l]]).items()))
               for l in ("M", "F", "S")}}
    (HERE / "step_176_check.json").write_text(
        json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
