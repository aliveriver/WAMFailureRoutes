"""Rung 4 used to be unreachable: gate.py passed q_hi=None as a literal.

Section 1's fourth rung fires when the event is necessary (L1/L2/L4), q_hat's 95%
upper bound is below 0.02, and there are zero 'event absent but successful'
candidate-columns.  Without q_hi the condition could never hold, so a necessary
event that is impossible-by-construction would have been explained by rung 6 or 8
('power insufficient' / 'same as success') instead.

This checks the boundary behaviour of the Wilson bound used for q_hi and confirms
that rung 4 fires exactly where it should.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gate as G  # noqa: E402


def wilson_cases():
    """q_hi = 1 - Wilson lower bound on the r=0-success success rate."""
    rows = []
    # (n_good, observed q) -> does q_hi fall below 0.02?
    for n_good, q in [(10, 0.0), (30, 0.0), (120, 0.0), (480, 0.0),
                      (120, 0.05), (120, 0.10), (120, 0.20)]:
        successes = round((1.0 - q) * n_good)
        lower = G._wilson_lower(successes, n_good)
        q_hi = None if lower is None else 1.0 - lower
        rows.append({"n_good": n_good, "q_observed": q,
                     "wilson_lower_success": None if lower is None else round(lower, 6),
                     "q_hi": None if q_hi is None else round(q_hi, 6),
                     "below_0.02": bool(q_hi is not None and q_hi < 0.02)})
    return rows


def main():
    print("Wilson bound on q:")
    for row in wilson_cases():
        print(f"  n_good={row['n_good']:4d} q_obs={row['q_observed']:.2f} "
              f"-> q_hi={row['q_hi']}  below 0.02: {row['below_0.02']}")

    print("\nrung 4 firing:")
    cases = [
        ("necessary event, q_hi<0.02, zero violations", "E_lift", 0.01, 0, True),
        ("necessary event, q_hi<0.02, but violations>0", "E_lift", 0.01, 3, False),
        ("necessary event, q_hi>=0.02", "E_lift", 0.5, 0, False),
        ("E_hold is not a necessity event", "E_hold", 0.01, 0, False),
    ]
    ok = True
    for name, label, q_hi, no_event, expect_fires in cases:
        result = G.reasons(label=label, delta=-0.2, within=-0.1, rho_success=0.7,
                           included=True,
                           holm_entry={"lo": -0.35, "hi": -0.05},
                           q_hi=q_hi, no_event=no_event)
        fired = any(REASON == G.REASON_4 for REASON in
                    [result["primary"]] + list(result["notes"]))
        status = "OK  " if fired == expect_fires else "FAIL"
        if fired != expect_fires:
            ok = False
        print(f"  {status} rung4_fired={fired} (expected {expect_fires})  {name}")

    out = Path(HERE) / "rung4_drill.json"
    out.write_text(json.dumps({"wilson": wilson_cases(), "pass": ok},
                              ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("\nall cases consistent" if ok else "\nFAILURES present")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
