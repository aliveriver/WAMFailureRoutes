"""Exercise every branch of the section-1 reason ladder with synthetic inputs.

The gate decides where this project stops, and its verdict is reported in Chinese
prose that must match the numbers.  Before the real K=8 numbers arrive, this
checks that each of the eight rungs fires on the input that should trigger it,
and that rung 3 in particular fires when the pooled Delta-rho looks good but the
within-state version does not -- the case the goal says must never be reported as
'events are stable'.

  python ladder_drill.py
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gate as G  # noqa: E402


def entry(delta, within, lo=None, hi=None, p=0.5):
    return {"delta_rho": delta, "delta_rho_within": within,
            "lo": lo if lo is not None else delta, "hi": hi if hi is not None else delta,
            "p_le_zero": p}


CASES = [
    ("rung 1: not tested", dict(label="E_lift", delta=None, within=None,
                                rho_success=0.5, included=False, holm_entry=None,
                                q_hi=0.1, no_event=0), 1),
    ("rung 2: success barely re-drawn", dict(label="E_lift", delta=0.02, within=0.01,
                                             rho_success=0.05, included=True,
                                             holm_entry=entry(0.02, 0.01, lo=0.001, hi=0.05),
                                             q_hi=0.2, no_event=5), 2),
    ("rung 3: pooled only (composition)", dict(label="E_lift", delta=0.15, within=-0.03,
                                               rho_success=0.7, included=True,
                                               holm_entry=entry(0.15, -0.03, lo=0.05, hi=0.25),
                                               q_hi=0.2, no_event=5), 3),
    ("rung 4: necessary event, q~0, zero violation", dict(label="E_lift", delta=-0.1,
                                                          within=-0.05, rho_success=0.7,
                                                          included=True,
                                                          holm_entry=entry(-0.1, -0.05,
                                                                           lo=-0.3, hi=-0.01),
                                                          q_hi=0.01, no_event=0), 4),
    ("rung 5: more stable but under 0.10", dict(label="E_lift", delta=0.06, within=0.02,
                                                rho_success=0.7, included=True,
                                                holm_entry=entry(0.06, 0.02, lo=0.01, hi=0.12),
                                                q_hi=0.3, no_event=9), 5),
    ("rung 6: interval spans 0 and 0.10", dict(label="E_lift", delta=0.05, within=0.01,
                                               rho_success=0.7, included=True,
                                               holm_entry=entry(0.05, 0.01, lo=-0.15, hi=0.22),
                                               q_hi=0.3, no_event=9), 6),
    ("rung 7: interval entirely below 0", dict(label="E_lift", delta=-0.25, within=-0.1,
                                               rho_success=0.7, included=True,
                                               holm_entry=entry(-0.25, -0.1, lo=-0.4, hi=-0.12),
                                               q_hi=0.3, no_event=9), 7),
    ("rung 8: same as success, under 0.10", dict(label="E_lift", delta=0.03, within=0.01,
                                                 rho_success=0.7, included=True,
                                                 holm_entry=entry(0.03, 0.01, lo=-0.02, hi=0.08),
                                                 q_hi=0.3, no_event=9), 8),
]


def main():
    failures = []
    for name, kwargs, expected in CASES:
        result = G.reasons(**kwargs)
        got = result.get("primary_index")
        ok = got == expected
        if not ok:
            failures.append({"case": name, "expected": expected, "got": got,
                             "primary": result.get("primary")})
        print(f"{'OK ' if ok else 'FAIL'}  rung {got} (expected {expected})  {name}")
        print(f"      primary: {result.get('primary')}")
        if result.get("notes"):
            print(f"      notes:   {'; '.join(result['notes'])}")

    print()
    if failures:
        print("FAILURES:", json.dumps(failures, ensure_ascii=False, indent=1))
    else:
        print("all eight rungs fire on the input that should trigger them")
    out = Path(HERE) / "ladder_drill.json"
    out.write_text(json.dumps({"cases": len(CASES), "failures": failures,
                               "pass": not failures}, ensure_ascii=False, indent=1) + "\n",
                   encoding="utf-8")
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
