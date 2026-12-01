"""Is the grid's over-prediction just an apples-to-oranges state set?

check_within_column_corr.py killed my first explanation (within-column correlation): the observed
residual variance is if anything LARGER than independence implies, ratio 1.069 for success and
1.037 for E_lift.  So the shrinkage story does not hold, and the over-prediction needs a different
cause.

The remaining suspect is a state-set mismatch.  The grid substitutes q_hat and p_b_hat measured on
the CELL level -- all 30 M states, using every candidate-column cell that exists -- while rho is
computed on the 8 states that have a complete grid.  Those are different state sets, and at K=7
they differ by 22 states.  If the 8 complete states have different rates from the 30, the grid is
being fed the wrong inputs and its over-prediction is an artefact of that, not a statement about
the decomposition.

This recomputes the four rates on exactly the states that enter rho, feeds them through the same
decomposition the grid uses, and compares.  If the gap closes, the explanation is the state set.
If it does not, the decomposition itself is what fails and I have to say so.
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


def complete_states(design, states):
    """The states pooled_components actually keeps: every cell of every label present."""
    K = design["columns_N"]
    keep = []
    for s in states:
        n_c = design["meta"][s].get("n_candidates") or 4
        ok = True
        for c in range(n_c):
            for j in range(1, K + 1):
                if design["columns"]["success"].get((s, c, j)) is None:
                    ok = False
                    break
            if not ok:
                break
        if ok:
            keep.append(s)
    return keep


def rates_on(design, states):
    """q, p_b, e_g, e_b for E_lift measured ONLY on the given states, cell level."""
    K = design["columns_N"]
    win_succ, lose_succ = [], []
    win_lift, lose_lift = [], []
    for s in states:
        n_c = design["meta"][s].get("n_candidates") or 4
        for c in range(n_c):
            r0 = design["r0"].get((s, c))
            if r0 is None:
                continue
            succ = [design["columns"]["success"].get((s, c, j)) for j in range(1, K + 1)]
            lift = [design["columns"].get("E_lift", {}).get((s, c, j)) for j in range(1, K + 1)]
            if any(v is None for v in succ):
                continue
            if r0:
                win_succ.extend(succ)
                win_lift.extend(v for v in lift if v is not None)
            else:
                lose_succ.extend(succ)
                lose_lift.extend(v for v in lift if v is not None)
    if not win_succ or not lose_succ:
        return None
    return {"success_g": float(np.mean(win_succ)), "success_b": float(np.mean(lose_succ)),
            "q": 1 - float(np.mean(win_succ)), "p_b": float(np.mean(lose_succ)),
            "e_g": float(np.mean(win_lift)) if win_lift else None,
            "e_b": float(np.mean(lose_lift)) if lose_lift else None,
            "cells_g": len(win_succ), "cells_b": len(lose_succ)}


def decompose(design, states, label, winners_rate, losers_rate):
    """Grid-style decomposition: candidate rates are winners_rate / losers_rate by r=0 class."""
    K = design["columns_N"]
    sc = sr = w = 0.0
    for s in states:
        n_c = design["meta"][s].get("n_candidates") or 4
        rates = []
        for c in range(n_c):
            r0 = design["r0"].get((s, c))
            if r0 is None:
                break
            rates.append(winners_rate if r0 else losers_rate)
        if len(rates) != n_c or n_c < 2:
            continue
        arr = np.array(rates)
        sc += arr.var(ddof=1)
        sr += float((arr * (1 - arr)).mean())
        w += 1
    if not w:
        return None
    sc /= w
    sr /= w
    return {"sigma2_c": sc, "sigma2_r": sr, "rho": sr / (sc + sr) if sc + sr > 0 else None,
            "states": w}


def main():
    protocol = json.loads((HERE / "protocol.json").read_text())
    design, info = R.build(HERE, protocol, MANIFEST,
                           str(HERE.parent / "stage0" / "events" / "initial_heights.json"))
    n_m = json.loads((HERE / "protocol_final.json").read_text())["configuration"]["n_M"]
    m_states = [s for s in protocol["order"]["M"][:n_m] if s in design["meta"]]
    keep = complete_states(design, m_states)
    print(f"K={design['columns_N']}  M states {len(m_states)}  with a complete grid {len(keep)}")
    print()

    results = json.loads((HERE / "dryrun_results.json").read_text())["M"]["rho"]
    iv = json.loads((HERE / "r0_breakdown_intervals.json").read_text())["E_lift"]

    for tag, subset in (("all 30 M states", m_states), ("the 8 complete states", keep)):
        got = rates_on(design, subset)
        if not got:
            print(f"{tag}: rates not computable")
            continue
        print(f"{tag} ({got['cells_g']}+{got['cells_b']} cells):")
        print(f"  q={got['q']:.4f}  p_b={got['p_b']:.4f}  e_g={got['e_g']:.4f}  "
              f"e_b={got['e_b']:.4f}")
        d = decompose(design, subset, "E_lift", got["e_g"], got["e_b"])
        if d:
            print(f"  decomposition -> sigma2_c={d['sigma2_c']:.5f} "
                  f"sigma2_r={d['sigma2_r']:.5f} rho={d['rho']:.4f}  ({d['states']} states)")
        d2 = decompose(design, subset, "success", 1 - got["q"], got["p_b"])
        if d2:
            print(f"  success       -> rho={d2['rho']:.4f}")
        print()

    print("measured rho on the 8 complete states:")
    print(f"  success {results['success']['rho']:.4f}   E_lift {results['E_lift']['rho']:.4f}")
    print()
    print("The question: does feeding the decomposition the rates measured on the SAME states")
    print("that enter rho close the gap?  If yes, the earlier over-prediction was a state-set")
    print("mismatch.  If no, the decomposition itself is what fails.")

    (HERE / "state_set_reconciliation.json").write_text(
        json.dumps({"K": design["columns_N"], "complete_states": len(keep)}, indent=1) + "\n",
        encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
