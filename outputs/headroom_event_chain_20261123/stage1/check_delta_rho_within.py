"""Compute Delta-rho_w now, and check it against Delta-rho on the same states.

Section 5.7 makes Delta-rho_w a second, independent condition on G2: a merged d-rho
that is positive only because of which states contributed is not a pass.  Section 5.3
weights each state by T_s built from the SUCCESS components, and both sides share that
weight, so the comparison is like for like.

The interesting quantity is the gap between merged d-rho and d-rho_w: it is exactly the
part attributable to state composition.  Section 1's two-state example shows the two can
have opposite signs, which is why the gate needs both.

Reported here on whatever columns exist now (K=5, r=5 still filling); this is a shape
check on the mechanism, not the gate.
"""
import json
import sys
from pathlib import Path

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
    K = design["columns_N"]
    print(f"M states: {len(states)}   columns on disk: K={K}")
    print()

    pooled_succ = A.pooled_components(design, "M", "success", states)
    rho_succ = pooled_succ.get("rho")
    print(f"rho_success (pooled, same subset) = {rho_succ}")
    print(f"  states_used={pooled_succ.get('states_used')} of "
          f"{pooled_succ.get('states_expected')}  "
          f"(states with an incomplete grid are skipped by pooled_components too)")
    print()

    header = f"{'event':10s} {'rho_L':>7s} {'d_rho':>7s} {'d_rho_w':>8s} {'gap':>7s} {'states':>7s} {'skipped':>18s}"
    print(header)
    rows = {}
    for label in A.EVENTS:
        pooled = A.pooled_components(design, "M", label, states)
        rho_l = pooled.get("rho")
        within = A.delta_rho_within(design, "M", label, states)
        d_rho = (None if rho_l is None or rho_succ is None else rho_succ - rho_l)
        d_w = within["delta_rho_within"]
        gap = (None if d_rho is None or d_w is None else d_rho - d_w)
        fmt = lambda v, w=7: "   None" if v is None else f"{v:{w}.3f}"
        skip = within["states_skipped"]
        print(f"{label:10s} {fmt(rho_l)} {fmt(d_rho)} {fmt(d_w, 8)} {fmt(gap)} "
              f"{within['states_used']:7d} "
              f"novar={skip['no_variation']:2d} zerow={skip['zero_weight']:2d} "
              f"incompl={skip['incomplete_grid']:2d}")
        rows[label] = {"rho_L": rho_l, "delta_rho": d_rho,
                       "delta_rho_within": d_w, "gap": gap,
                       "states_used": within["states_used"],
                       "skipped": skip}
        total = (within["states_used"] + sum(skip.values()))
        if total != len(states):
            print(f"           ACCOUNTING MISMATCH: {total} != {len(states)}")

    print()
    print("section 5.7 needs BOTH delta_rho >= 0.10 with a Holm lower bound > 0 AND")
    print("delta_rho_w > 0.  Sign agreement between the two is the first thing to look at:")
    for label, row in rows.items():
        d, w = row["delta_rho"], row["delta_rho_within"]
        if d is None or w is None:
            print(f"  {label:10s} not computable")
            continue
        same = (d > 0) == (w > 0)
        print(f"  {label:10s} d_rho={d:+.3f}  d_rho_w={w:+.3f}  "
              f"{'same sign' if same else 'OPPOSITE SIGN (composition-driven)'}")

    out = {"K": K, "states": len(states), "rho_success": rho_succ, "rows": rows}
    (HERE / "delta_rho_within_now.json").write_text(
        json.dumps(out, indent=1, ensure_ascii=False, default=float) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
