"""Does the headroom renormalisation only matter when states drop out?

The three pooled_* weight fixes change numbers by dividing by the surviving weight.  Two
things must hold, or the fix is itself a bug:

  1. When every state has a complete grid, the division is by 1 and every number is
     unchanged from before the fix.
  2. The loaned-out anchor values still reproduce exactly: the pilot's O1 0.1146 and
     OL 0.0625 at K=3 over 8 states.  Those were recorded before the fix, so they double
     as a regression test.

If (1) fails the fix altered a quantity it should not touch; if (2) fails the fix broke
a known result.
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path("/home/Data3/duankaidi/WAMFailureRoutes/headroom_event_chain_20261123/stage1")
sys.path.insert(0, str(HERE))
import analysis as A  # noqa: E402
import run_analysis as R  # noqa: E402


def legacy_headroom(design, layer, states):
    """The pre-fix version: plain weighted sum, no renormalisation."""
    weights = {s: 1.0 / len(states) for s in states}
    totals = {"O1": 0.0, "Oin": 0.0, "OL": 0.0}
    for s in states:
        matrix = A.state_matrix(design, layer, "success", s)
        if matrix is None:
            continue
        head = A.state_headroom(matrix)
        for key in totals:
            totals[key] += weights[s] * head[key]
    return totals


def main():
    protocol = json.loads((HERE / "protocol.json").read_text())
    design, info = R.build(HERE, protocol,
                           str(HERE.parent / "stage0" / "candidates.json"),
                           str(HERE.parent / "stage0" / "events" / "initial_heights.json"))

    # K=3: the 8 pilot M states are complete
    design3 = dict(design)
    design3["columns"] = {label: {k: v for k, v in table.items() if k[2] <= 3}
                          for label, table in design["columns"].items()}
    design3["columns_N"] = 3
    complete = [s for s in A.order_states(design3, "M")
                if A.state_matrix(design3, "M", "success", s) is not None]
    print(f"complete K=3 M states: {len(complete)}")

    fixed = A.pooled_headroom(design3, "M", complete)
    old = legacy_headroom(design3, "M", complete)
    print()
    print(f"{'key':6s} {'before fix':>12s} {'after fix':>12s} {'diff':>10s}")
    worst = 0.0
    for key in ("O1", "Oin", "OL"):
        d = abs(fixed[key] - old[key])
        worst = max(worst, d)
        print(f"{key:6s} {old[key]:12.6f} {fixed[key]:12.6f} {d:10.2e}")
    print(f"states_used={fixed['states_used']}  weight_used={fixed['weight_used']:.6f}")

    print()
    print("pilot anchors recorded before the fix: O1 0.1146, OL 0.0625")
    print(f"  recomputed O1 = {fixed['O1']:.6f}")
    print(f"  recomputed OL = {fixed['OL']:.6f}")
    anchor_ok = (abs(fixed["O1"] - 0.1146) < 5e-4 and abs(fixed["OL"] - 0.0625) < 5e-4)
    identity_ok = worst < 1e-12

    # and the case that motivated the fix: a state set with gaps
    print()
    gaps = [s for s in A.order_states(design, "M") if A.state_matrix(design, "M", "success", s) is None]
    some = complete + gaps[:5]
    fixed_g = A.pooled_headroom(design, "M", some)
    old_g = legacy_headroom(design, "M", some)
    print(f"with {len(gaps[:5])} incomplete states added (K={design['columns_N']}, "
          f"{len(some)} ordered):")
    print(f"  before fix O1={old_g['O1']:.6f} OL={old_g['OL']:.6f} "
          f"(weight_used={fixed_g['weight_used']:.4f})")
    print(f"  after  fix O1={fixed_g['O1']:.6f} OL={fixed_g['OL']:.6f}")
    shrunk = abs(old_g["OL"]) < abs(fixed_g["OL"]) - 1e-9
    print(f"  the un-renormalised version understates OL: {shrunk}")

    ok = bool(identity_ok and anchor_ok)
    print()
    print(f"identity on a complete grid: {identity_ok}")
    print(f"pilot anchors reproduced   : {anchor_ok}")
    print(f"overall                    : {ok}")

    out = {"complete_states": len(complete), "max_diff_complete": worst,
           "O1": fixed["O1"], "OL": fixed["OL"], "anchor_ok": bool(anchor_ok),
           "identity_ok": bool(identity_ok), "understates_when_gaps": bool(shrunk),
           "pass": ok}
    (HERE / "headroom_renorm_check.json").write_text(
        json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
