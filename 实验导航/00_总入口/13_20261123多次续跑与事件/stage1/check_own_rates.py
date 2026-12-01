"""Does using each candidate's OWN rate fix the decomposition's over-prediction?

Two explanations are dead: within-column correlation (observed residual variance is if anything
larger than independence implies) and a state-set mismatch (the rates are identical on 30 states
and on the 8 that enter rho).  What remains is the binarisation.

Section 1's derivation assigns every r=0 winning candidate the rate 1-q and every r=0 losing
candidate the rate p_b.  That assumes all candidates in a class share one true rate.  If the true
rates are spread out within a class, that extra spread inflates sigma_c^2 and lowers rho -- which
is the direction of the observed shortfall, and it would mean q and p_b are first moments being
asked to stand in for a second moment.

This tests it by estimating each candidate's rate directly as its mean over the K columns, and
running the same two-way decomposition on those rates.  If rho then lands near the measured value,
the binarisation was the problem and the fix is to feed the decomposition estimated candidate rates
rather than class averages.  If it still misses, the decomposition is not the operative model for
this data at all.

Caveat stated up front: the per-candidate mean over K=7 columns is itself noisy, and noise in a
candidate's rate inflates the observed spread of rates, i.e. this version could overshoot in the
other direction.  So agreement is informative and disagreement is not automatically fatal.
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path("/srv/wam/data/WAMFailureRoutes/headroom_event_chain_20261123/stage1")
sys.path.insert(0, str(HERE))
import run_analysis as R  # noqa: E402

MANIFEST = ("/srv/wam/data/WAMFailureRoutes/libero_spatial_action_consequence_20261116"
            "/revision_20261118/delivery_20261119/final_audit/candidates.json")
LABELS = ("success", "E_lift", "E_hold")


def main():
    protocol = json.loads((HERE / "protocol.json").read_text())
    design, info = R.build(HERE, protocol, MANIFEST,
                           str(HERE.parent / "stage0" / "events" / "initial_heights.json"))
    n_m = json.loads((HERE / "protocol_final.json").read_text())["configuration"]["n_M"]
    m_states = [s for s in protocol["order"]["M"][:n_m] if s in design["meta"]]
    K = design["columns_N"]
    results = json.loads((HERE / "dryrun_results.json").read_text())["M"]["rho"]
    print(f"K={K}, {len(m_states)} M states")
    print()

    print(f"{'label':10s} {'states':>6s} {'rho from own rates':>19s} {'measured':>9s} "
          f"{'diff':>8s}")
    rows = []
    for label in LABELS:
        sc = sr = w = 0.0
        for s in m_states:
            n_c = design["meta"][s].get("n_candidates") or 4
            rates = []
            ok = True
            for c in range(n_c):
                vals = [design["columns"].get(label, {}).get((s, c, j))
                        for j in range(1, K + 1)]
                if any(v is None for v in vals):
                    ok = False
                    break
                rates.append(float(np.mean(vals)))
            if not ok or len(rates) < 2:
                continue
            arr = np.array(rates)
            sc += arr.var(ddof=1)
            sr += float((arr * (1 - arr)).mean())
            w += 1
        if not w:
            print(f"{label:10s} no state with a full grid")
            continue
        sc /= w
        sr /= w
        rho = sr / (sc + sr) if sc + sr > 0 else None
        meas = results[label]["rho"]
        diff = (rho - meas) if (rho is not None and meas is not None) else None
        print(f"{label:10s} {int(w):6d} "
              f"{('%.4f' % rho) if rho is not None else '-':>19s} "
              f"{('%.4f' % meas) if meas is not None else '-':>9s} "
              f"{('%+.4f' % diff) if diff is not None else '-':>8s}")
        rows.append({"label": label, "states": w, "rho_own_rates": rho, "rho_measured": meas,
                     "difference": diff, "sigma2_c": sc, "sigma2_r": sr})

    print()
    print("Compare with the binarised version from check_state_set.py:")
    print("  E_lift 0.979 / success 0.935 against measured 0.774 / 0.493.")
    print()
    ok = [r for r in rows if r["difference"] is not None]
    if ok:
        worst = max(abs(r["difference"]) for r in ok)
        print(f"largest absolute gap with the candidate's own rate: {worst:.4f}")
        if worst < 0.10:
            print("So the binarisation WAS the problem: feeding estimated candidate rates")
            print("reproduces the measured rho.  q and p_b are first moments and cannot stand")
            print("in for the second moment that rho depends on.")
        else:
            print("Even with each candidate's own rate the gap stays large, so the two-way")
            print("decomposition is not the operative model for this data -- the binarisation")
            print("is not the whole story and I should stop attributing the gap to it.")

    (HERE / "own_rate_decomposition.json").write_text(
        json.dumps({"K": K, "rows": rows}, indent=1, ensure_ascii=False) + "\n",
        encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
