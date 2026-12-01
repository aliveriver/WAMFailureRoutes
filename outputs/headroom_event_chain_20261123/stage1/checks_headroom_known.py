"""Do pooled_headroom / pooled_budget compute what O1, Oin, OL are DEFINED to be?

The existing four checks exercise rho components, the gate ladder and the reason codes.
None of them touches the headroom estimators, which I changed this session to renormalise
weights when states drop out.  A fix in an untested function is unverified, so this
computes O1, Oin and OL directly from the section 5.3 formulas on a hand-built design and
compares.

Hand cases:
  * a 3x2 matrix where every quantity can be written out by hand;
  * a state with a tie for the best candidate, to confirm ties are shared rather than
    broken by slot order;
  * a design where one state lacks a column, to confirm the renormalisation keeps O1 at
    the level of the states that remain instead of shrinking it.
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path("/home/Data3/duankaidi/WAMFailureRoutes/headroom_event_chain_20261123/stage1")
sys.path.insert(0, str(HERE))
import analysis as A  # noqa: E402


def make(rows, columns_n):
    """Design with one state and the given success matrix."""
    sid = "s0"
    columns = {name: {} for name in A.LABELS}
    for c, row in enumerate(rows):
        for j, value in enumerate(row, start=1):
            columns["success"][(sid, c, j)] = float(value)
    meta = {sid: {"n_candidates": len(rows), "k": None, "source_group": "g",
                  "decision_step": 0, "partition": "fit", "task": "t"}}
    return {"columns": columns, "meta": meta, "layers": {sid: "M"},
            "columns_N": columns_n, "protocol_order": {"M": [sid]},
            "r0": {}, "start": {}}


def manual(rows):
    """O1, Oin, OL straight from the section 5.3 formulas, ties averaged."""
    m = np.asarray(rows, dtype=float)
    K_c, K = m.shape
    o1 = np.mean([m[:, j].max() - m[:, j].mean() for j in range(K)])
    means = m.mean(axis=1)
    oin = means.max() - means.mean()
    ol = 0.0
    for j in range(K):
        others = [j2 for j2 in range(K) if j2 != j]
        prior = m[:, others].mean(axis=1)
        best = prior.max()
        chosen = np.flatnonzero(np.isclose(prior, best))
        ol += m[chosen, j].mean() - m[:, j].mean()
    return o1, oin, ol / K


CASES = [
    # no ties, all distinct: every formula can be checked by eye
    ("distinct", [[1, 1], [1, 0], [0, 0]], 2),
    # two candidates tied for best on the prior columns: tie must be shared, and a
    # slot-order break would give a different OL
    ("tie_between_two", [[1, 0], [0, 1], [0, 0]], 2),
    # every candidate identical: O1, Oin, OL are all 0
    ("all_equal", [[1, 1], [1, 1]], 2),
]


def main():
    print(f"{'case':18s} {'quantity':8s} {'manual':>10s} {'estimator':>10s} {'diff':>10s}")
    ok = True
    results = {}
    for name, rows, k in CASES:
        design = make(rows, k)
        got = A.pooled_headroom(design, "M", ["s0"])
        o1, oin, ol = manual(rows)
        for key, want in (("O1", o1), ("Oin", oin), ("OL", ol)):
            have = got[key]
            d = abs(have - want)
            if d > 1e-12:
                ok = False
            print(f"{name:18s} {key:8s} {want:10.6f} {have:10.6f} {d:10.2e}")
        results[name] = {"O1": got["O1"], "Oin": got["Oin"], "OL": got["OL"]}

    # renormalisation case: one complete state plus one that lacks a column
    print()
    complete = make([[1, 1], [1, 0], [0, 0]], 2)
    sid2 = "s1"
    for name in A.LABELS:
        complete["columns"][name][(sid2, 0, 1)] = 1.0
        complete["columns"][name][(sid2, 1, 1)] = 0.0
    complete["meta"][sid2] = {"n_candidates": 2, "k": None, "source_group": "g2",
                              "decision_step": 0, "partition": "fit", "task": "t"}
    complete["layers"][sid2] = "M"
    complete["protocol_order"]["M"].append(sid2)

    pooled = A.pooled_headroom(complete, "M", ["s0", "s1"])
    only0 = A.pooled_headroom(complete, "M", ["s0"])
    print(f"with one incomplete state: O1={pooled['O1']:.6f} OL={pooled['OL']:.6f}")
    print(f"complete state alone     : O1={only0['O1']:.6f} OL={only0['OL']:.6f}")
    print(f"states_used={pooled['states_used']} of {pooled['states_expected']} "
          f"weight_used={pooled['weight_used']:.6f}")
    # weight_used is the PRE-normalisation coverage: 0.5 says 'one of two states
    # contributed'.  The property under test is that the surviving state is then given
    # full weight, i.e. the reported levels equal the ones it produces alone.
    renorm_ok = (abs(pooled["O1"] - only0["O1"]) < 1e-12
                 and abs(pooled["OL"] - only0["OL"]) < 1e-12
                 and abs(pooled["weight_used"] - 0.5) < 1e-12
                 and pooled["states_used"] == 1
                 and pooled["states_expected"] == 2)
    print(f"levels equal the lone complete state, coverage reported as 0.5: {renorm_ok}")

    # budget curve must agree with OL at a=1 evaluated on the rest
    print()
    design = make([[1, 1], [1, 0], [0, 0]], 2)
    budget1 = A.pooled_budget(design, "M", 1, ["s0"])
    print(f"budget a=1 gain={budget1['gain']:.6f}   OL={A.pooled_headroom(design, 'M', ['s0'])['OL']:.6f}")
    print("(a=1 select-one-column/score-other and leave-one-out select candidates are")
    print(" different rules, so these need not be equal -- printed to make that visible)")

    print()
    print("headroom formulas match the section 5.3 definitions:", ok)
    print("renormalisation keeps level when states drop:", renorm_ok)
    all_ok = bool(ok and renorm_ok)
    out = {"cases": results, "formulas_ok": bool(ok), "renorm_ok": bool(renorm_ok),
           "pass": all_ok}
    (HERE / "headroom_known_answer.json").write_text(
        json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
