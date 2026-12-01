"""The oracle budget curve is not monotone.  It should be, and it is computed on the wrong partition.

budget_a* enumerates every C(K,a) partition and averages: select on the chosen columns, score on
the rest.  oracle_a* does something different -- it takes the FIRST a columns as the selection set
and the trailing K-a as the scoring set, computes the best candidate's mean on the trailing block,
and subtracts that block's mean.  One partition, not the average over all of them.

That difference matters for two reasons.

It is not comparable to budget_a*.  Section 5.3 subtracts these two to get headroom at each budget,
and subtracting a fixed-partition oracle from an all-partitions gain compares two different
estimands.

And it produces a non-monotone curve.  Measured: 0.1146, 0.1313, 0.1250, 0.0938 for a=1,2,3,6.  An
oracle ceiling should not rise when the selection set grows -- more information about which
candidate is best, with fewer columns to score on, cannot make the achievable gain larger.  Here it
does, because with a=2 the trailing block is columns 2..6 and with a=1 it is 1..6; those are
different column subsets with different noise, so the numbers are not on a common footing at all.

This recomputes the oracle the same way budget_gain does -- enumerate all C(K,a) partitions,
average -- and prints both side by side so the size of the discrepancy is on the record.
"""
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

HERE = Path("/home/Data3/duankaidi/WAMFailureRoutes/headroom_event_chain_20261123/stage1")
sys.path.insert(0, str(HERE))
import analysis as A  # noqa: E402
import run_analysis as R  # noqa: E402

MANIFEST = ("/home/Data3/duankaidi/WAMFailureRoutes/libero_spatial_action_consequence_20261116"
            "/revision_20261118/delivery_20261119/final_audit/candidates.json")


def oracle_all_partitions(matrix, a):
    """Ceiling averaged over every C(K,a) partition, matching budget_gain."""
    K_c, K = matrix.shape
    if a >= K:
        return None
    gains = []
    for chosen in combinations(range(K), a):
        rest = [j for j in range(K) if j not in chosen]
        value = matrix[:, rest].mean(axis=1)
        gains.append(value.max() - value.mean())
    return float(np.mean(gains))


def main():
    protocol = json.loads((HERE / "protocol.json").read_text())
    design, info = R.build(HERE, protocol, MANIFEST,
                           str(HERE.parent / "stage0" / "events" / "initial_heights.json"))
    n_m = json.loads((HERE / "protocol_final.json").read_text())["configuration"]["n_M"]
    states = [s for s in protocol["order"]["M"][:n_m] if s in design["meta"]]
    K = design["columns_N"]
    results = json.loads((HERE / "dryrun_results.json").read_text())["M"]

    budgets = [1, 2, K // 2, K - 1]
    print(f"K={K}  a in {budgets}")
    print()
    print(f"{'a':>3s} {'budget_gain':>12s} {'oracle_stored':>14s} {'oracle_all':>11s} "
          f"{'stored-all':>11s}")
    rows = []
    for a in budgets:
        gains, oracles = [], []
        for s in states:
            m = A.state_matrix(design, "M", "success", s)
            if m is None:
                continue
            g = A.budget_gain(m, a)
            o = oracle_all_partitions(m, a)
            if g is None or o is None:
                continue
            gains.append(g)
            oracles.append(o)
        if not gains:
            continue
        bg = float(np.mean(gains))
        oa = float(np.mean(oracles))
        stored = (results.get(f"oracle_a{a}") or {}).get("gain")
        diff = (stored - oa) if stored is not None else None
        print(f"{a:3d} {bg:12.4f} {('%.4f' % stored) if stored is not None else '-':>14s} "
              f"{oa:11.4f} {('%+.4f' % diff) if diff is not None else '-':>11s}")
        rows.append({"a": a, "budget_gain": bg, "oracle_stored": stored,
                     "oracle_all_partitions": oa, "difference": diff,
                     "states_used": len(gains)})
    print()

    seq_stored = [r["oracle_stored"] for r in rows if r["oracle_stored"] is not None]
    seq_all = [r["oracle_all_partitions"] for r in rows]
    def mono(seq):
        return all(seq[i] >= seq[i + 1] - 1e-12 for i in range(len(seq) - 1))
    print(f"stored oracle monotone non-increasing in a? {mono(seq_stored)}  {['%.4f' % v for v in seq_stored]}")
    print(f"all-partition oracle monotone?            {mono(seq_all)}  {['%.4f' % v for v in seq_all]}")
    print()
    if not mono(seq_all):
        print("Even the all-partition version is NOT monotone.  That is expected and not a bug:")
        print("a larger selection set leaves FEWER columns to score on, so the scoring half is")
        print("noisier and the realised ceiling can wobble.  Monotonicity would hold for the")
        print("population quantity, not for a finite-sample estimate of it.")
    if not mono(seq_stored):
        print()
        print("The STORED curve is non-monotone at a=1->2, which is the signature of the fixed-")
        print("partition definition: a=1 scores on columns 1..6 while a=2 scores on 2..6, so the")
        print("two points are averaged over different column subsets and cannot be ordered.")
        print("The available-space figure quoted in section 5.3 uses oracle_a1, where the fixed")
        print("partition and the all-partition version coincide only by accident.")

    (HERE / "oracle_budget_check.json").write_text(
        json.dumps({"K": K, "rows": rows,
                    "stored_monotone": mono(seq_stored),
                    "all_partitions_monotone": mono(seq_all)},
                   indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
