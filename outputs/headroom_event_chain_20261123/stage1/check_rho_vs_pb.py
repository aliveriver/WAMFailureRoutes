"""Does rho_success fall below p_b the way section 1 says it must?

Section 1 pre-registers E[rho_success] = p_b for the 3-win-1-loss structure, then adds a
corollary: the four candidates in a column share a continuation seed and their commands are
nearly identical, so same-column outcomes are positively correlated; that part is absorbed
into the column effect, sigma2_r shrinks, and p_b becomes an UPPER BOUND rather than a point
prediction.

On the K=5 tree rho_success = 0.400 while p_b_hat is 0.622 (all cells) or 0.745 (complete
grids).  The direction matches the corollary.  But 'below the bound' is satisfied by almost
any number, so the check is not whether rho < p_b -- it is whether the gap is consistent with
same-column correlation, which can be measured directly: the intra-column correlation of the
residuals.

This computes that correlation, then asks what rho_success would be if it were removed.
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

    comp = A.pooled_components(design, "M", "success", states)
    rho = comp["rho"]
    print(f"rho_success (components) = {rho}")
    print(f"sigma2_c = {comp['sigma2_c']}, sigma2_r = {comp['sigma2_r']}")
    print()

    # same-column correlation: within a state, correlate residuals across columns.
    # If columns are positively correlated the off-diagonal residual correlation is > 0,
    # which is exactly the mechanism that makes p_b an upper bound.
    pairs = []
    for s in states:
        m = A.state_matrix(design, "M", "success", s)
        if m is None:
            continue
        z = m - m.mean(axis=0, keepdims=True)          # remove column effect
        z = z - z.mean(axis=1, keepdims=True)          # remove candidate effect
        k = z.shape[1]
        for i in range(k):
            for j in range(i + 1, k):
                a, b = z[:, i], z[:, j]
                if a.std() > 0 and b.std() > 0:
                    pairs.append(float(np.corrcoef(a, b)[0, 1]))
    if pairs:
        mean_r = float(np.mean(pairs))
        print(f"same-column residual correlation: mean = {mean_r:+.4f} over {len(pairs)} column pairs")
        if mean_r > 0:
            print("  positive, as section 1's corollary assumes: the column effect absorbs")
            print("  shared variation, which is why p_b is an upper bound and not a prediction")
        else:
            print("  NOT positive -- the corollary's mechanism does not show up here, so the")
            print("  gap between rho_success and p_b needs a different explanation")
    else:
        mean_r = None
        print("no usable column pairs (too few complete states)")

    print()
    breakdown = A.r0_class_breakdown(design, "M", states)
    p_b = breakdown.get("p_b")
    print(f"p_b (all cells) = {p_b}")
    if rho is not None and p_b is not None:
        gap = p_b - rho
        print(f"p_b - rho_success = {gap:+.4f}")
        print()
        # Two separate conditions, and the first version of this line collapsed them into
        # `gap >= 0` alone, so it printed 'Both conditions hold' while the same run had just
        # reported a NEGATIVE same-column correlation.  Kept apart now.
        print(f"condition 1, rho_success <= p_b: {'holds' if gap >= 0 else 'VIOLATED'} "
              f"(gap {gap:+.4f})")
        corr_ok = mean_r is not None and mean_r > 0
        print(f"condition 2, same-column correlation > 0: "
              f"{'holds' if corr_ok else 'DOES NOT HOLD'} "
              f"(mean {mean_r:+.4f})" if mean_r is not None
              else "condition 2, same-column correlation: not measurable")
        print()
        if gap >= 0 and not corr_ok:
            print("The inequality rho <= p_b holds, but the mechanism section 1 gives for it")
            print("does not: same-column residuals are negatively correlated here, so the")
            print("column effect is not absorbing shared variation.  The gap of "
                  f"{gap:+.4f} therefore needs a different account -- most likely the")
            print("coverage difference below, since rho and p_b are computed on different")
            print("state sets.  Reporting the inequality as confirming the corollary would")
            print("be overclaiming.")
        elif gap >= 0 and corr_ok:
            print("Both conditions hold: rho <= p_b, and same-column correlation is positive")
            print("as the corollary assumes.")
        print()
        print("Caveat that must travel with this comparison: rho_success uses 8 of 30 states")
        print("(complete grids only) while p_b above uses every cell.  The paired version")
        print(f"p_b = {(A.r0_class_breakdown(design, 'M', states, require_full_grid=True) or {}).get('p_b')}")
        print("is the one that belongs beside rho; quoting the all-cells figure instead")
        print("mixes two state sets, the same error the report already warns about in section 6.")

    out = {"rho_success": rho, "p_b_all_cells": p_b,
           "same_column_residual_corr": mean_r,
           "pairs": len(pairs)}
    (HERE / "rho_vs_pb_check.json").write_text(
        json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
