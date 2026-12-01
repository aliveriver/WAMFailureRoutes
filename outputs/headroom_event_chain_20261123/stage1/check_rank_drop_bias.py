"""Does dropping constant-rating states bias rho_rank upward?

Section 5.3 drops a state when the rating (success mean over the remaining columns) is
constant across candidates.  Those states are exactly the ones where every candidate looks
alike, so a selector cannot gain there and a rank correlation is undefined.  Dropping them
is correct, but it means the reported rho_rank averages over states that ARE separable --
so it answers 'when candidates differ, does the event track success' and not 'on average
over all states'.

That is a real scope limit worth stating, and it has a testable consequence: if the
dropped states are genuinely undifferentiated, then a state's chance of being kept should
not correlate with how well the event would have predicted in the states that were kept.
A sharper test is available though: compute, for the kept states, what rho_rank would be
if we DIDN'T drop constant columns but instead scored them as zero.  If the two agree
closely the drop is not doing much; if they differ, the drop is selecting an easier
population and the number must be labelled that way.

This runs on the K=3 pilot grid, so the result is a sign/scale check, not a magnitude.
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path("/home/Data3/duankaidi/WAMFailureRoutes/headroom_event_chain_20261123/stage1")
sys.path.insert(0, str(HERE))
import analysis as A  # noqa: E402
import run_analysis as R  # noqa: E402


def rho_rank_zeroing_constants(design, layer, label, states, direction=1):
    """Same per-state average, but constant columns contribute 0 instead of being dropped.

    That is exactly what Spearman gives for a constant vector anyway, so this variant
    keeps every state rather than only the separable ones.
    """
    K = design["columns_N"]
    values = []
    kept_all = 0
    kept_strict = 0
    for s in states:
        matrix = A.state_matrix(design, layer, label, s)
        if matrix is None:
            continue
        per_column = []
        for j in range(K):
            score = matrix[:, j] * direction
            others = [j2 for j2 in range(K) if j2 != j]
            rating = np.nanmean(matrix[:, others], axis=1)
            if np.allclose(rating, rating[0]):
                per_column.append(0.0)          # constant rating -> no information
                continue
            if np.allclose(score, score[0]):
                per_column.append(0.0)          # constant score -> no information
                continue
            r = A.spearman(score, rating)
            per_column.append(0.0 if r is None else r)
        if per_column:
            values.append(float(np.mean(per_column)))
            kept_all += 1
        strict = A.state_rank_correlation(design, layer, label, s, direction)
        # state_rank_correlation returns (rho, tau), not a dict
        if strict and strict[0] is not None:
            kept_strict += 1
    return {"rho_rank_including_constants": (float(np.mean(values)) if values else None),
            "states_all": kept_all, "states_strict": kept_strict}


def main():
    protocol = json.loads((HERE / "protocol.json").read_text())
    design, info = R.build(HERE, protocol,
                           str(HERE.parent / "stage0" / "candidates.json"),
                           str(HERE.parent / "stage0" / "events" / "initial_heights.json"))
    design["columns"] = {label: {k: v for k, v in table.items() if k[2] <= 3}
                         for label, table in design["columns"].items()}
    design["columns_N"] = 3
    states = [s for s in A.order_states(design, "M") if s in design["meta"]]

    def direction(label):
        return -1 if label == "E_drop" else 1

    print(f"{'label':10s} {'strict':>9s} {'n':>4s} {'const=0':>9s} {'n':>4s} {'shift':>8s}")
    out = {}
    for label in ("success",) + A.EVENTS:
        strict = A.pooled_rank_correlation(design, "M", label, states,
                                           direction=direction(label))
        alt = rho_rank_zeroing_constants(design, "M", label, states,
                                         direction=direction(label))
        a = strict.get("rho_rank")
        b = alt["rho_rank_including_constants"]
        shift = None if a is None or b is None else b - a
        fa = "None" if a is None else f"{a:+.3f}"
        fb = "None" if b is None else f"{b:+.3f}"
        fs = "None" if shift is None else f"{shift:+.3f}"
        print(f"{label:10s} {fa:>9s} {str(alt['states_strict']):>4s} "
              f"{fb:>9s} {str(alt['states_all']):>4s} {fs:>8s}")
        out[label] = {"strict": a, "strict_states": alt["states_strict"],
                      "including_constants": b, "all_states": alt["states_all"],
                      "shift": shift}

    print()
    print("if the shift is small, dropping undifferentiated states is harmless and the")
    print("reported rho_rank can be read as 'among states where candidates differ'.")
    print("if it is large, the number describes a selected population and must say so.")

    (HERE / "rank_drop_bias.json").write_text(
        json.dumps(out, indent=1, ensure_ascii=False, default=float) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
