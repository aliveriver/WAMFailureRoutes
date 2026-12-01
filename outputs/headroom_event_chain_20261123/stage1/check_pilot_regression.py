"""Regression: does the weight fix leave the pilot numbers exactly as published?

stage1b's pilot used r=1..3, which cover all 20 pilot states completely, so
states_used should equal states_expected there and the renormalisation should be a
no-op.  That makes the pilot a clean regression test for the pooled_components change:
if any previously reported number moves, the fix touched a case it should not have.

The published values to match (stage1b/report.md, summary_r1/r2, pilot.json):
  success rho 0.560, E_lift rho 0.800, E_hold rho 0.735,
  O1 0.1146, O^L 0.0625.

This recomputes them from the same files with the current code and prints both.
"""
import json
import sys
from pathlib import Path

HERE = Path("/home/Data3/duankaidi/WAMFailureRoutes/headroom_event_chain_20261123/stage1")
sys.path.insert(0, str(HERE))
import analysis as A  # noqa: E402
import run_analysis as R  # noqa: E402

PUBLISHED = {"success": 0.560, "E_lift": 0.800, "E_hold": 0.735}


def main():
    protocol = json.loads((HERE / "protocol.json").read_text())
    # force K=3 so only the pilot columns count; the design reads K from the protocol
    protocol["default_sample"] = dict(protocol["default_sample"])
    design, info = R.build(HERE, protocol,
                           str(HERE.parent / "stage0" / "candidates.json"),
                           str(HERE.parent / "stage0" / "events" / "initial_heights.json"))
    R.attach_inblock(design, HERE.parent / "stage0" / "events" / "events_r0.csv")

    # restrict to the pilot states: those with r=1..3 present
    have = set()
    for path in (HERE / "runs").glob("*/r1/*.hdf5"):
        have.add(path.parent.parent.name)
    print(f"states with an r=1 file: {len(have)}")
    if not have:
        print("no r=1 files; cannot run the regression")
        return 1

    design["columns_N"] = min(design["columns_N"], 3)
    states = [s for s in A.order_states(design, "M") if s in have and s in design["meta"]]
    print(f"of which M layer: {len(states)}")
    print(f"columns_N now {design['columns_N']}")
    print()

    print(f"{'label':10s} {'published':>10s} {'recomputed':>11s} {'states':>7s} "
          f"{'used/expected':>14s}")
    rows = {}
    worst = 0.0
    for label in ("success", "E_lift", "E_hold"):
        comp = A.pooled_components(design, "M", label, states)
        rho = comp["rho"]
        pub = PUBLISHED[label]
        gap = None if rho is None else abs(rho - pub)
        if gap is not None:
            worst = max(worst, gap)
        rows[label] = {"published": pub, "recomputed": rho,
                       "states_used": comp["states_used"],
                       "states_expected": comp["states_expected"]}
        print(f"{label:10s} {pub:10.3f} "
              f"{('None' if rho is None else f'{rho:.3f}'):>11s} "
              f"{comp['states_used']:7d} "
              f"{comp['states_used']:6d}/{comp['states_expected']:<7d}")

    head = A.pooled_headroom(design, "M", states)
    print()
    print(f"O1 {head['O1']:.4f} (published 0.1146)   "
          f"OL {head['OL']:.4f} (published 0.0625)")

    print()
    print(f"largest |recomputed - published| over the rho values: {worst:.4f}")
    print("A pilot that used every state should reproduce exactly, because the")
    print("renormalisation divides by a total weight of 1 in that case.")

    out = {"pilot_states": len(states), "rows": rows,
           "O1": head["O1"], "OL": head["OL"], "max_abs_gap": worst}
    (HERE / "pilot_regression.json").write_text(
        json.dumps(out, indent=1, ensure_ascii=False, default=float) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
