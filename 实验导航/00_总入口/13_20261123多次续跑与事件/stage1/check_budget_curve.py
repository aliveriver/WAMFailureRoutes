"""Does the budget curve behave the way its own construction requires?

Section 5.3 asks for a=1, 2, K/2, K-1: select on a columns, score on the remaining K-a, and
average over every subset.  Two properties must hold for any correct implementation:

  1. gain(a) is non-decreasing in a -- more columns to select on cannot hurt, because the
     selection is averaged over all subsets and the oracle bound is taken the same way;
  2. gain(a) <= oracle(a), since the oracle knows the best candidate and the selector does
     not.

The reported table has gain rising 0.065 -> 0.097 and oracle NOT monotone (0.119, 0.141,
0.135, 0.156), and available space dipping to 0.041 at a=3 before returning to 0.059 at a=5.
A dip is possible in principle if the oracle bound's own estimator is noisy, but it should be
traceable, not assumed.  This recomputes the curve from the design and checks both properties,
so the table is known to be arithmetically sound rather than merely plausible.
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path("/srv/wam/data/WAMFailureRoutes/headroom_event_chain_20261123/stage1")
sys.path.insert(0, str(HERE))
import analysis as A  # noqa: E402
import run_analysis as R  # noqa: E402

MANIFEST = ("/srv/wam/data/WAMFailureRoutes/libero_spatial_action_consequence_20261116"
            "/revision_20261118/delivery_20261119/final_audit/candidates.json")


def main():
    protocol = json.loads((HERE / "protocol.json").read_text())
    design, _ = R.build(HERE, protocol, MANIFEST,
                        str(HERE.parent / "stage0" / "events" / "initial_heights.json"))
    final = json.loads((HERE / "protocol_final.json").read_text())["configuration"]
    states = [s for s in protocol["order"]["M"][: final["n_M"]] if s in design["meta"]]

    K = design["columns_N"]
    grid = sorted({1, 2, K // 2, K - 1})
    print(f"K = {K}, a grid = {grid}")

    def f(v):
        return "       -" if v is None else f"{v:8.4f}"

    print(f"{'a':>2s} {'gain':>8s} {'oracle':>8s} {'slack':>8s} {'states':>7s}")
    rows = []
    for a in grid:
        g = A.pooled_budget(design, "M", a, states)
        o = A.pooled_oracle_budget(design, "M", a, states)
        gv, ov = g.get("gain"), o.get("gain")
        n = g.get("states_used")
        slack = (ov - gv) if (gv is not None and ov is not None) else None
        print(f"{a:2d} {f(gv)} {f(ov)} {f(slack)} {str(n):>7s}")
        rows.append((a, gv, ov, slack, n))

    print()
    ok = True
    # 1. monotone gain
    vals = [(a, g) for a, g, _, _, _ in rows if g is not None]
    breaks = [(a1, g1, a2, g2) for (a1, g1), (a2, g2) in zip(vals, vals[1:]) if g2 < g1 - 1e-12]
    print("gain non-decreasing:")
    if breaks:
        for a1, g1, a2, g2 in breaks:
            print(f"  VIOLATED a={a1}->{a2}: {g1:.4f} -> {g2:.4f}")
        ok = False
    else:
        print("  yes")
    # 2. gain <= oracle
    viol = [(a, g, o) for a, g, o, _, _ in rows if g is not None and o is not None and g > o + 1e-12]
    print("gain <= oracle:")
    if viol:
        for a, g, o in viol:
            print(f"  VIOLATED a={a}: gain {g:.4f} > oracle {o:.4f}")
        ok = False
    else:
        print("  yes")

    print()
    print("Now the dip in available space.  Section 5.3 defines it as oracle - gain at the")
    print("same a, so a dip means the two curves moved in opposite directions between two")
    print("values of a.  That is possible when the a-column selector and the oracle are")
    print("estimated on different subsets, but it needs saying rather than being left for a")
    print("reader to notice as an apparent inconsistency.")
    slack_rows = [(a, s) for a, _, _, s, _ in rows if s is not None]
    if len(slack_rows) >= 2:
        worst = min(slack_rows, key=lambda t: t[1])
        best = max(slack_rows, key=lambda t: t[1])
        print(f"  available space ranges {best[1]:.4f} (a={best[0]}) down to "
              f"{worst[1]:.4f} (a={worst[0]})")
        if worst[0] != min(a for a, _ in slack_rows):
            print(f"  the minimum is NOT at the smallest a, so the curve is not simply")
            print(f"  'more columns always help' in this metric")

    out = {"rows": [{"a": a, "gain": g, "oracle": o, "slack": s, "states": n}
                    for a, g, o, s, n in rows],
           "monotone_gain": not breaks, "gain_within_oracle": not viol}
    (HERE / "budget_curve_check.json").write_text(
        json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
