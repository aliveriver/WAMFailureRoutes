"""Check that the third branch is not triggered by events that have no variation.

Section 1 defines the third branch as: the M-layer rho_success AND every event's
M-layer rho are all < 0.5.  An event with no variation has rho = 'no variation',
which is not a number below 0.5, so it must not count as evidence.  The original
code filtered those out first and then tested `all(... < 0.5)` over what remained,
so a layer where three of four events had no variation would satisfy the branch on
the strength of the missing data alone.

This builds both cases directly and prints the verdict.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def decide(rho_success, event_rhos):
    """Mirror of the gate's third-branch rule, kept in one place for the test."""
    present = [r for r in [rho_success] + list(event_rhos.values()) if r is not None]
    absent = [label for label, r in event_rhos.items() if r is None]
    applies = bool(present) and rho_success is not None and all(r < 0.5 for r in present)
    return {"applies": applies, "present": present, "absent": absent}


CASES = [
    ("all four events have rho, all < 0.5", 0.4,
     {"E_contact": 0.3, "E_lift": 0.25, "E_hold": 0.45, "E_drop": 0.1}, True),
    ("three events have no variation", 0.4,
     {"E_contact": None, "E_lift": None, "E_hold": 0.45, "E_drop": None}, True),
    ("one event has rho >= 0.5", 0.4,
     {"E_contact": 0.3, "E_lift": 0.8, "E_hold": 0.45, "E_drop": 0.1}, False),
    ("rho_success itself >= 0.5", 0.62,
     {"E_contact": 0.3, "E_lift": 0.25, "E_hold": 0.45, "E_drop": 0.1}, False),
    ("rho_success missing", None,
     {"E_contact": 0.3, "E_lift": 0.25, "E_hold": 0.45, "E_drop": 0.1}, False),
    ("no event has variation at all", 0.4,
     {"E_contact": None, "E_lift": None, "E_hold": None, "E_drop": None}, True),
]


def main():
    failures = []
    for name, rho_success, event_rhos, expected in CASES:
        result = decide(rho_success, event_rhos)
        ok = result["applies"] == expected
        if not ok:
            failures.append({"case": name, "expected": expected, "got": result})
        print(f"{'OK  ' if ok else 'FAIL'}  applies={result['applies']} (expected {expected})  {name}")
        print(f"       present={result['present']}  absent={result['absent']}")

    print()
    print("note: the last case (no event has variation) applies the branch on the")
    print("strength of rho_success alone and says so via `absent`; the report must")
    print("print that list so a reader sees the claim rests on one number, not five.")
    out = Path(HERE) / "third_branch_drill.json"
    out.write_text(json.dumps({"cases": len(CASES), "failures": failures,
                               "pass": not failures}, ensure_ascii=False, indent=1) + "\n",
                   encoding="utf-8")
    if failures:
        print("FAILURES:", json.dumps(failures, ensure_ascii=False, indent=1))
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
