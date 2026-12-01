"""If two states carry three quarters of O^L, what happens when they are removed?

G1_COVERAGE.md shows O^L = 0.100 over 8 usable states, with the top two contributing 75%.
That makes the estimate sensitive to whether those particular states are representative.
Leave-one-out and drop-largest-k quantify how much, so the report can say plainly how much
of G1 rests on how few states.

This is a sensitivity description, not a change to any threshold or estimator: the gate
still uses the pooled estimate over all usable states.
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path("/home/Data3/duankaidi/WAMFailureRoutes/headroom_event_chain_20261123/stage1")
sys.path.insert(0, str(HERE))
import analysis as A  # noqa: E402
import run_analysis as R  # noqa: E402

MANIFEST = ("/home/Data3/duankaidi/WAMFailureRoutes/libero_spatial_action_consequence_20261116"
            "/revision_20261118/delivery_20261119/final_audit/candidates.json")


def main():
    protocol = json.loads((HERE / "protocol.json").read_text())
    design, _ = R.build(HERE, protocol, MANIFEST,
                        str(HERE.parent / "stage0" / "events" / "initial_heights.json"))
    final = json.loads((HERE / "protocol_final.json").read_text())["configuration"]
    states = [s for s in protocol["order"]["M"][: final["n_M"]] if s in design["meta"]]

    base = A.pooled_headroom(design, "M", states)
    usable = [s for s in states if A.state_matrix(design, "M", "success", s) is not None]
    print(f"usable M states: {len(usable)} of {len(states)}")
    print(f"full O^L = {base['OL']:.6f}  O1 = {base['O1']:.6f}  "
          f"states_used = {base['states_used']}")
    print()

    per_state = {}
    for sid, item in (base.get("per_state") or {}).items():
        v = item.get("OL") if isinstance(item, dict) else item
        if v is not None:
            per_state[sid] = float(v)
    ordered = sorted(per_state.items(), key=lambda kv: -abs(kv[1]))

    print("leave-one-out (drop the single largest contributor each time):")
    remaining = list(usable)
    for k in range(1, 4):
        drop = ordered[k - 1][0]
        remaining = [s for s in remaining if s != drop]
        head = A.pooled_headroom(design, "M", remaining)
        verdict = "G1 would FAIL" if (head["OL"] is None or head["OL"] < 0.05) else "still >= 0.05"
        print(f"  drop {k} ({drop[:20]}): O^L = {head['OL']:.6f}  "
              f"states = {head['states_used']}  {verdict}")

    print()
    print("drop the k largest contributors outright:")
    for k in (1, 2, 3, 4):
        drop = {sid for sid, _ in ordered[:k]}
        keep = [s for s in usable if s not in drop]
        head = A.pooled_headroom(design, "M", keep)
        value = head["OL"]
        v = "None" if value is None else f"{value:.6f}"
        verdict = ("unestimable" if value is None
                   else ("G1 would FAIL" if value < 0.05 else "still >= 0.05"))
        print(f"  drop {k}: O^L = {v}  states = {head['states_used']}  {verdict}")

    print()
    print("The gate uses the full estimate; these lines say how much of it is two states.")

    out = {"usable": len(usable), "total": len(states),
           "OL_full": base["OL"], "O1_full": base["O1"],
           "top": [{"state": sid, "OL": v} for sid, v in ordered[:4]]}
    (HERE / "g1_sensitivity.json").write_text(
        json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
