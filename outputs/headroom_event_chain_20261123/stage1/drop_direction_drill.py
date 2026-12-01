"""Does E_drop's rank correlation use the direction section 5.2 fixes?

Section 5.2 gives each event a scoring direction: L1/L2/L3 higher-is-better, L4
(E_drop) lower-is-better.  pooled_rank_correlation multiplies the score by `direction`
before ranking, so passing +1 for E_drop measures the opposite of what the goal asks:
a candidate that drops the object would score as if it were better.

run_analysis passed direction for delta_selection but not for the rank tables, and
rank_intervals had the same omission, so the point estimate and its bootstrap interval
were both inverted for E_drop.

This builds a synthetic state where dropping is perfectly aligned with failing and
checks the sign flips with the direction argument.
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import analysis as A  # noqa: E402


def build():
    """One state, 4 candidates, 4 columns.  E_drop is 1 exactly for the bad candidate."""
    sid, group = "state_syn", "group_syn"
    columns = {"success": {}, "E_contact": {}, "E_lift": {}, "E_hold": {}, "E_drop": {}}
    # candidate 0 is good (always succeeds), candidate 3 bad (never succeeds)
    good = {0, 1, 2}
    rng = np.random.default_rng(7)
    for c in range(4):
        for j in range(1, 5):
            columns["success"][(sid, c, j)] = 1.0 if c in good else 0.0
            columns["E_contact"][(sid, c, j)] = 1.0
            columns["E_lift"][(sid, c, j)] = 1.0 if c in good else 0.0
            columns["E_hold"][(sid, c, j)] = 60.0 if c in good else 1.0
            # dropping happens only for the failing candidate: lower is better, and
            # this is perfectly anti-correlated with success if read raw
            columns["E_drop"][(sid, c, j)] = 0.0 if c in good else 1.0
    meta = {sid: {"n_candidates": 4, "k": 3, "source_group": group,
                  "decision_step": 0, "partition": "fit", "task": "t"}}
    return {"columns": columns, "meta": meta, "layers": {sid: "M"}, "columns_N": 4,
            "protocol_order": {"M": [sid]}, "r0": {}, "start": {}}


def main():
    design = build()
    states = ["state_syn"]
    print(f"{'label':10s} {'direction':>9s} {'rho_rank':>10s} {'tau_b':>8s}")
    rows = {}
    for label in ("success", "E_lift", "E_drop"):
        for direction in (1, -1):
            result = A.pooled_rank_correlation(design, "M", label, states, direction=direction)
            rows[f"{label}:{direction}"] = result
            rho_text = "None" if result["rho_rank"] is None else f"{result['rho_rank']:+.3f}"
            tau_text = "None" if result["tau_b"] is None else f"{result['tau_b']:+.3f}"
            print(f"{label:10s} {direction:9d} {rho_text:>10s} {tau_text:>8s}")

    # the discriminating fact: with the correct direction E_drop should agree in sign
    # with success, because 'did not drop' and 'succeeded' are the same partition here
    correct = rows["E_drop:-1"]["rho_rank"]
    wrong = rows["E_drop:1"]["rho_rank"]
    success = rows["success:1"]["rho_rank"]
    ok = (correct is not None and wrong is not None and success is not None
          and np.isclose(correct, success, atol=1e-9)
          and np.isclose(wrong, -success, atol=1e-9))
    print()
    print(f"success rho_rank                : {success:+.3f}")
    print(f"E_drop with direction=-1 (right): {correct:+.3f}   (should equal success)")
    print(f"E_drop with direction=+1 (wrong): {wrong:+.3f}   (should be the negative)")
    print()
    print("direction handling correct:", ok)

    out = {"rows": {k: {"rho_rank": v["rho_rank"], "tau_b": v["tau_b"]}
                    for k, v in rows.items()}, "pass": bool(ok)}
    (HERE / "drop_direction_drill.json").write_text(
        json.dumps(out, indent=1) + "\n", encoding="utf-8")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
