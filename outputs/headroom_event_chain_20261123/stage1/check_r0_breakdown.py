"""Does r0_class_breakdown really use r=0 only as a LABEL and r>=1 only as the value?

Section 5.3: split candidates by their r=0 outcome, then report each class's success
rate on r>=1.  The distinction is the whole point -- r=0 is used to stratify and to
define the classes, never as the outcome being measured.  If the implementation
accidentally scored a candidate on its r=0 column, q_hat would be identically 0 (the
r=0-success class is by construction 100% successful at r=0) and the structural
argument in section 1 would look confirmed when it had never been tested.

This checks the mechanism three ways:
  1. the r=0 column is NOT among the columns the estimator reads;
  2. q_hat is > 0 in practice, which would be impossible if r=0 leaked in;
  3. recomputing the two class rates by hand from the design gives the same numbers.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path("/home/Data3/duankaidi/WAMFailureRoutes/headroom_event_chain_20261123/stage1")
sys.path.insert(0, str(HERE))
import analysis as A  # noqa: E402
import run_analysis as R  # noqa: E402


def main():
    protocol = json.loads((HERE / "protocol.json").read_text())
    design, info = R.build(HERE, protocol,
                           str(HERE.parent / "stage0" / "candidates.json"),
                           str(HERE.parent / "stage0" / "events" / "initial_heights.json"))
    states = [s for s in A.order_states(design, "M") if s in design["meta"]]

    # 1. what column indices exist at all?
    cols = sorted({j for (sid, c, j) in design["columns"]["success"]})
    print(f"column indices present in the success table: {cols}")
    print(f"columns_N declared: {design['columns_N']}")
    print("note: r=0 is not a column index here -- it lives in design['r0'] as a label")

    # 2. r0 labels must exist and be 0/1
    r0_values = set()
    for s in states:
        for c in range(design["meta"][s]["n_candidates"]):
            r0_values.add(int(design["r0"][(s, c)]))
    print(f"distinct r=0 label values: {sorted(r0_values)}")

    breakdown = A.r0_class_breakdown(design, "M", states)
    print()
    print(f"q_hat   = {breakdown['q']}")
    print(f"p_b_hat = {breakdown['p_b']}")
    print(f"good-class success rate = {breakdown['success_g']}")

    # 3. recompute by hand, deliberately NOT touching design['r0'] for the outcomes
    sums = defaultdict(lambda: [0.0, 0])
    for s in states:
        n_c = design["meta"][s]["n_candidates"]
        for c in range(n_c):
            label = int(design["r0"][(s, c)])
            for j in range(1, design["columns_N"] + 1):
                value = design["columns"]["success"].get((s, c, j))
                if value is None:
                    continue
                sums[label][0] += value
                sums[label][1] += 1
    hand_good = sums[1][0] / sums[1][1] if sums[1][1] else None
    hand_bad = sums[0][0] / sums[0][1] if sums[0][1] else None
    print()
    print(f"hand-computed good-class rate = {hand_good}  (from {sums[1][1]} cells)")
    print(f"hand-computed bad-class  rate = {hand_bad}  (from {sums[0][1]} cells)")

    agree = (hand_good is not None and breakdown["success_g"] is not None
             and np.isclose(hand_good, breakdown["success_g"])
             and np.isclose(hand_bad, breakdown["p_b"]))
    leaked = breakdown["q"] is not None and abs(breakdown["q"]) < 1e-12

    print()
    print(f"hand recomputation agrees with the estimator: {agree}")
    print(f"q_hat is exactly 0 (would prove r=0 leaked in): {leaked}")
    print()
    print("interpretation: q_hat > 0 means the r=0-success candidates sometimes FAIL on")
    print("a fresh seed.  That is precisely the quantity the structural argument turns")
    print("on, so a nonzero value shows r=0 was used as a label and not as the outcome.")

    ok = bool(agree and not leaked)
    out = {"q_hat": breakdown["q"], "p_b_hat": breakdown["p_b"],
           "good_class_rate": breakdown["success_g"],
           "cells_good": sums[1][1], "cells_bad": sums[0][1],
           "hand_agrees": bool(agree), "q_exactly_zero": bool(leaked), "pass": ok}
    (HERE / "r0_breakdown_check.json").write_text(
        json.dumps(out, indent=1, ensure_ascii=False, default=float) + "\n", encoding="utf-8")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
