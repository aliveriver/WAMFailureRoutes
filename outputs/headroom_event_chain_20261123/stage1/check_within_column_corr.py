"""Test section 1 point 2's mechanism directly: is sigma_r^2 smaller than independence implies?

Section 1 registers a mechanism, not just a prediction.  Same-column candidates share the
continuation seed and have near-identical commands, so their outcomes are positively correlated;
that correlation is absorbed by the column effect, which shrinks sigma_r^2, which is why p_b is an
upper bound on rho_success rather than a point prediction.

Last round I found the grid over-predicts rho for BOTH the success and the event label, and I
attributed it to this mechanism.  Attribution is not evidence.  The mechanism makes a specific
quantitative claim that can be checked without any reference to the grid:

    observed sigma_r^2  <  mean_c p_c(1-p_c)  computed from the ESTIMATED candidate rates

because mean_c p_c(1-p_c) is exactly what sigma_r^2 would be if the K columns of a candidate were
independent Bernoulli draws at that candidate's own rate.  Any shortfall is variance that the
column effect removed, i.e. correlation.

For a compound-symmetric model, if a fraction rho_w of a candidate's cell variance is a common
column shock, the residual keeps (1 - rho_w) of it, so the ratio observed/independence estimates
1 - rho_w and rho_w is the implied within-column correlation.  That is the number section 1
describes qualitatively.

This is reported for the success label and for each event, on the M layer at whatever K is
currently complete, and it says plainly how many states it used.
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
LABELS = ("success", "E_contact", "E_lift", "E_hold", "E_drop")


def state_grids(design, layer, label, states):
    """{state: (K_c, K) array of labels} for states with a complete grid."""
    K = design["columns_N"]
    out = {}
    for s in states:
        n_c = design["meta"][s].get("n_candidates") or 4
        mat = np.full((n_c, K), np.nan)
        ok = True
        for c in range(n_c):
            for j in range(1, K + 1):
                v = design["columns"].get(label, {}).get((s, c, j))
                if v is None:
                    ok = False
                    break
                mat[c, j - 1] = float(v)
            if not ok:
                break
        if ok:
            out[s] = mat
    return out


def main():
    protocol = json.loads((HERE / "protocol.json").read_text())
    design, info = R.build(HERE, protocol, MANIFEST,
                           str(HERE.parent / "stage0" / "events" / "initial_heights.json"))
    n_m = json.loads((HERE / "protocol_final.json").read_text())["configuration"]["n_M"]
    states = [s for s in protocol["order"]["M"][:n_m] if s in design["meta"]]
    K = design["columns_N"]
    print(f"M layer, K={K}, {len(states)} states")
    print()

    rows = []
    print(f"{'label':11s} {'states':>6s} {'obs sigma_r^2':>14s} {'indep. value':>13s} "
          f"{'ratio':>7s} {'implied rho_w':>14s}")
    for label in LABELS:
        grids = state_grids(design, "M", label, states)
        if not grids:
            print(f"{label:11s} no complete state")
            continue
        obs = []
        indep = []
        for s, mat in grids.items():
            n_c, k = mat.shape
            # observed: residual mean square of the two-way table
            grand = mat.mean()
            row = mat.mean(axis=1)
            col = mat.mean(axis=0)
            resid = mat - row[:, None] - col[None, :] + grand
            ss_r = (resid ** 2).sum()
            ms_r = ss_r / ((n_c - 1) * (k - 1))
            obs.append(ms_r)
            # independence value from the candidate's own rate
            p = np.clip(mat.mean(axis=1), 1e-9, 1 - 1e-9)
            indep.append(float((p * (1 - p)).mean()))
        obs_m = float(np.mean(obs))
        ind_m = float(np.mean(indep))
        ratio = obs_m / ind_m if ind_m > 0 else None
        rho_w = 1 - ratio if ratio is not None else None
        print(f"{label:11s} {len(grids):6d} {obs_m:14.5f} {ind_m:13.5f} "
              f"{('%.3f' % ratio) if ratio is not None else '—':>7s} "
              f"{('%.3f' % rho_w) if rho_w is not None else '—':>14s}")
        rows.append({"label": label, "states": len(grids), "sigma2_r_observed": obs_m,
                     "sigma2_r_independence": ind_m, "ratio": ratio,
                     "implied_within_column_corr": rho_w})

    print()
    print("How to read this: ratio < 1 means the observed residual variance is smaller than")
    print("independent draws at the same candidate rates would give, which is exactly the")
    print("shrinkage section 1 point 2 describes.  implied rho_w is the fraction of a cell's")
    print("variance attributable to a common column shock.")
    print()
    enough = [r for r in rows if r["states"] >= 10 and r["ratio"] is not None]
    if not enough:
        print(f"VERDICT: no label has 10 or more complete states (max "
              f"{max((r['states'] for r in rows), default=0)}), so the mechanism stays")
        print("untested -- the same limitation reported before, now stated with the count.")
    else:
        for r in enough:
            if r["ratio"] < 1:
                print(f"{r['label']}: ratio {r['ratio']:.3f} < 1 with {r['states']} states -- "
                      f"shrinkage present, mechanism supported "
                      f"(implied within-column corr {r['implied_within_column_corr']:.3f}).")
            else:
                print(f"{r['label']}: ratio {r['ratio']:.3f} >= 1 -- no shrinkage; the "
                      f"mechanism does not explain this label.")

    (HERE / "within_column_corr.json").write_text(
        json.dumps({"K": K, "rows": rows}, indent=1, ensure_ascii=False) + "\n",
        encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
