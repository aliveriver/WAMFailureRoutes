"""Test section 1's pre-registered identity: E[rho_success] = p_b.

Section 1 derives that for a 3-win-1-loss state whose three good candidates truly
succeed with probability 1 and whose bad candidate succeeds with p_b, the redraw
ratio for success equals p_b exactly.  That is a falsifiable statement about the
structure of this benchmark, and it is the premise behind the whole prediction grid
in section 4.3.

Only r=1..4 are complete so far, so K=4 here rather than the frozen K=8.  Fewer
columns means a noisier rho and a stronger small-sample bias, so this is an early
consistency check, not the measurement.  It reports:
  * rho_success at K=4 on the M layer,
  * p_b_hat and q_hat from the r=0 split,
  * the same identity evaluated on the sub-majority that are 3-win states,
  * and the r=0-success class success rate, since rho_success is weighted by (1-p_b)
    rather than being the plain mean of per-state p_b.
"""
import json
import sys
from pathlib import Path

HERE = Path("/srv/wam/data/WAMFailureRoutes/headroom_event_chain_20261123/stage1")
sys.path.insert(0, str(HERE))
import analysis as A  # noqa: E402
import run_analysis as R  # noqa: E402


def main():
    protocol = json.loads((HERE / "protocol.json").read_text())
    design, info = R.build(HERE, protocol,
                           str(HERE.parent / "stage0" / "candidates.json"),
                           str(HERE.parent / "stage0" / "events" / "initial_heights.json"))
    R.attach_inblock(design, HERE.parent / "stage0" / "events" / "events_r0.csv")
    states = [s for s in A.order_states(design, "M") if s in design["meta"]]
    K = design["columns_N"]

    # how complete is the grid?  a state only contributes to rho if it has every
    # candidate x column cell, and r=5 is only a few files in
    complete = []
    per_state_cols = {}
    for s in states:
        cols = {j for (sid, c, j) in design["columns"]["success"] if sid == s}
        per_state_cols[s] = len(cols)
        n_c = design["meta"][s]["n_candidates"]
        if all((s, c, j) in design["columns"]["success"]
               for c in range(n_c) for j in range(1, K + 1)):
            complete.append(s)

    print(f"M states {len(states)}, columns declared K={K}")
    from collections import Counter
    print(f"columns actually present per state: {dict(sorted(Counter(per_state_cols.values()).items()))}")
    print(f"states with the FULL {K}-column grid: {len(complete)}")
    if not complete:
        print("\nno state is complete yet -- rho is undefined, which is what the")
        print("earlier None meant.  p_b/q below still come from whatever cells exist.")
    states_for_rho = complete

    comp = A.pooled_components(design, "M", "success", states_for_rho or states)
    breakdown = A.r0_class_breakdown(design, "M", states)
    rho = comp["rho"] if complete else None
    p_b = breakdown["p_b"]
    q = breakdown["q"]
    success_g = breakdown["success_g"]

    print()
    print(f"rho_success (K={K})            : {rho}")
    print(f"p_b_hat  (r=0 losers' rate)  : {p_b}")
    print(f"q_hat    (1 - good rate)     : {q}")
    print(f"r=0-success class rate       : {success_g}")
    print()
    if rho is not None and p_b is not None:
        print(f"rho - p_b = {rho - p_b:+.4f}")
        print(f"rho - (1-q) = {rho - success_g:+.4f}   <- the other candidate identity")
    print()
    print("section 1 says rho equals p_b when the good candidates truly succeed with")
    print("probability 1 and columns are independent.  Two effects push the observed")
    print("value away: shared seeds within a column shrink sigma2_r (section 1 point 2),")
    print("and K=4 inflates the small-sample bias in a ratio estimator.")

    # the 3-win subset, where the derivation is exact
    three = [s for s in states_for_rho if design["meta"][s]["k"] == 3]
    if three:
        comp3 = A.pooled_components(design, "M", "success", three)
        bd3 = A.r0_class_breakdown(design, "M", three)
        print()
        print(f"3-win states only ({len(three)}):")
        print(f"  rho_success = {comp3['rho']}")
        print(f"  p_b_hat     = {bd3['p_b']}")
        if comp3["rho"] is not None and bd3["p_b"] is not None:
            print(f"  rho - p_b   = {comp3['rho'] - bd3['p_b']:+.4f}")

    out = {"K_on_disk": K, "states": len(states), "rho_success": rho,
           "p_b_hat": p_b, "q_hat": q, "good_class_rate": success_g,
           "note": "partial data, K=4 not the frozen K=8; early consistency check only"}
    (HERE / "rho_identity_early.json").write_text(
        json.dumps(out, indent=1, ensure_ascii=False, default=float) + "\n", encoding="utf-8")
    print()
    print("wrote rho_identity_early.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
