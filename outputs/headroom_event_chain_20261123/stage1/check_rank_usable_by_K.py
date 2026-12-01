"""At what K does the rank correlation become computable at all?

check_rank_sign gave states_used=2 for success at K=3.  That is not bad luck; it follows
from the definition.  pooled_rank_correlation skips a column when either the score or the
rating is constant, and the rating is the success mean over the remaining K-1 columns.  At
K=3 that mean is taken over 2 columns, so a state whose candidates are all-success or
all-failure -- or where 2 columns cannot separate 4 candidates -- yields a constant rating
and is dropped.

Section 5.3 chose K=8 partly for this reason (§5.6: 'at K=4 split-half has only 3 splits').
This measures how many states survive at each K so the report can state the constraint
with numbers instead of asserting it.
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path("/home/Data3/duankaidi/WAMFailureRoutes/headroom_event_chain_20261123/stage1")
sys.path.insert(0, str(HERE))
import analysis as A  # noqa: E402
import run_analysis as R  # noqa: E402


def count_usable(design, layer, label, states, direction=1):
    """How many states would contribute a defined rho_rank at this K."""
    used = 0
    reasons = {"constant_score": 0, "constant_rating": 0, "incomplete": 0,
               "too_few_columns": 0}
    K = design["columns_N"]
    for s in states:
        matrix = A.state_matrix(design, layer, label, s)
        if matrix is None:
            reasons["incomplete"] += 1
            continue
        scored = 0
        for j in range(K):
            score = matrix[:, j] * direction
            others = [j2 for j2 in range(K) if j2 != j]
            if not others:
                continue
            if np.allclose(score, score[0]):
                continue
            rating = np.nanmean(matrix[:, others], axis=1)
            if np.allclose(rating, rating[0]):
                continue
            scored += 1
        if scored:
            used += 1
        else:
            reasons["too_few_columns"] += 1
    return used, reasons


def main():
    protocol = json.loads((HERE / "protocol.json").read_text())
    base, info = R.build(HERE, protocol,
                         str(HERE.parent / "stage0" / "candidates.json"),
                         str(HERE.parent / "stage0" / "events" / "initial_heights.json"))
    order = [s for s in A.order_states(base, "M") if s in base["meta"]]

    print("usable states for rho_rank(success) as K grows")
    print("(restricted to the states that actually have that many columns)")
    print()
    print(f"{'K':>3s} {'states with K cols':>18s} {'usable':>8s} {'const rating':>13s}")
    rows = []
    for K in (3, 4, 5, 6, 8):
        design = dict(base)
        design["columns"] = {label: {k: v for k, v in table.items() if k[2] <= K}
                             for label, table in base["columns"].items()}
        design["columns_N"] = K
        present = [s for s in order
                   if A.state_matrix(design, "M", "success", s) is not None]
        if not present:
            print(f"{K:3d} {0:18d} {'-':>8s} {'-':>13s}")
            rows.append({"K": K, "states": 0, "usable": 0})
            continue
        used, reasons = count_usable(design, "M", "success", present)
        print(f"{K:3d} {len(present):18d} {used:8d} {reasons['too_few_columns']:13d}")
        rows.append({"K": K, "states": len(present), "usable": used,
                     "const_rating_or_score": reasons["too_few_columns"]})

    print()
    print("reading: at small K the success mean over the remaining columns is often")
    print("constant across candidates, so the state is skipped and never enters the")
    print("secondary endpoint.  K=8 is what makes section 5.3's rank evidence exist.")

    (HERE / "rank_usable_by_K.json").write_text(
        json.dumps({"rows": rows}, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
