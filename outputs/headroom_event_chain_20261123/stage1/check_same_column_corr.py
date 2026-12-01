"""Why is the same-column residual correlation negative when the candidates are near-identical?

Section 2.1 says 530 of 562 states have within-state normalised RMS below 5% (median 0.33%),
so the four candidate command blocks are nearly the same.  Section 1's corollary then says
same-column outcomes should be POSITIVELY correlated, because they share a continuation seed
and see nearly the same commands.  Measured: -0.0844.

A negative residual correlation is not a small deviation from 'positive but weak'; it has the
opposite sign.  Either a few states dominate the average, or the sign flips systematically
with something.  This breaks the average down by state and by decision_step so the cause is
visible rather than inferred.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path("/home/Data3/duankaidi/WAMFailureRoutes/headroom_event_chain_20261123/stage1")
sys.path.insert(0, str(HERE))
import analysis as A  # noqa: E402
import run_analysis as R  # noqa: E402

MANIFEST = ("/home/Data3/duankaidi/WAMFailureRoutes/libero_spatial_action_consequence_20261116"
            "/revision_20261118/delivery_20261119/final_audit/candidates.json")


def per_state_corr(design, state):
    m = A.state_matrix(design, "M", "success", state)
    if m is None or m.shape[1] < 2:
        return None
    z = m - m.mean(axis=0, keepdims=True)
    z = z - z.mean(axis=1, keepdims=True)
    vals = []
    k = z.shape[1]
    for i in range(k):
        for j in range(i + 1, k):
            a, b = z[:, i], z[:, j]
            if a.std() > 0 and b.std() > 0:
                vals.append(float(np.corrcoef(a, b)[0, 1]))
    return (float(np.mean(vals)) if vals else None), len(vals)


def main():
    protocol = json.loads((HERE / "protocol.json").read_text())
    design, _ = R.build(HERE, protocol, MANIFEST,
                        str(HERE.parent / "stage0" / "events" / "initial_heights.json"))
    final = json.loads((HERE / "protocol_final.json").read_text())["configuration"]
    states = [s for s in protocol["order"]["M"][: final["n_M"]] if s in design["meta"]]

    print(f"{'state':26s} {'ds':>4s} {'corr':>8s} {'pairs':>6s}")
    by_step = defaultdict(list)
    rows = []
    for s in states:
        got = per_state_corr(design, s)
        if got is None or got[0] is None:
            continue
        value, n = got
        ds = design["meta"][s].get("decision_step")
        rows.append((s, ds, value, n))
        by_step[ds].append(value)
        print(f"{s[:26]:26s} {str(ds):>4s} {value:+8.4f} {n:6d}")

    print()
    if rows:
        vals = [r[2] for r in rows]
        print(f"states with a computable correlation: {len(rows)}")
        print(f"mean = {np.mean(vals):+.4f}   median = {np.median(vals):+.4f}   "
              f"min = {min(vals):+.4f}   max = {max(vals):+.4f}")
        neg = sum(1 for v in vals if v < 0)
        print(f"states with negative correlation: {neg} of {len(vals)}")
        print()
        print("by decision_step:")
        for ds in sorted(by_step, key=lambda x: (x is None, x)):
            v = by_step[ds]
            print(f"  ds={ds}: n={len(v)}  mean={np.mean(v):+.4f}  "
                  f"negatives={sum(1 for x in v if x < 0)}")
        print()
        # is the average driven by a minority?
        vals_sorted = sorted(vals)
        without_worst = float(np.mean(vals_sorted[1:])) if len(vals) > 1 else None
        print(f"mean after dropping the most negative state: {without_worst}")
        print(f"mean after dropping the most positive state: "
              f"{np.mean(vals_sorted[:-1]) if len(vals) > 1 else None}")
        print()
        print("If dropping one state flips the sign, the average is not a stable property of")
        print("the layer and the corollary cannot be judged from it either way.")

    out = {"states": len(rows),
           "mean": float(np.mean([r[2] for r in rows])) if rows else None,
           "median": float(np.median([r[2] for r in rows])) if rows else None,
           "negatives": sum(1 for r in rows if r[2] < 0),
           "by_step": {str(k): [float(x) for x in v] for k, v in by_step.items()},
           "rows": [{"state": r[0], "ds": r[1], "corr": r[2], "pairs": r[3]} for r in rows]}
    (HERE / "same_column_corr_check.json").write_text(
        json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
