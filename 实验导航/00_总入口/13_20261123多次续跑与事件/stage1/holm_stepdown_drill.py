"""Does the Holm step-down actually block, or does each event pass on its own alpha?

Before this fix gate.py tested every event independently: `if delta>=0.10 and lo>0
and within>0: passed.append(label)`.  Holm's whole point is that a later, looser alpha
is only available if everything before it passed.  With independent testing, an event
ranked second could clear its alpha_2 = 0.025 interval while the first failed at
alpha_1 = 0.0125 -- exactly the outcome Holm forbids.

This drives the logic both ways on synthetic event tables: one where the first event
fails and a later one would pass on its own interval, and one where they pass in order.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gate as G  # noqa: E402


def decide(ordered, events):
    """The step-down rule, mirrored from gate.main so it can be tested alone."""
    passed, blocked, rows = [], False, []
    for label in ordered:
        entry = events.get(label)
        if entry is None or not entry.get("included"):
            continue
        delta = entry.get("delta_rho")
        within = entry.get("delta_rho_within")
        interval = entry.get("holm") or {}
        own = bool(delta is not None and delta >= 0.10 and interval.get("lo") is not None
                   and interval["lo"] > 0 and within is not None and within > 0)
        if blocked:
            status = "not_tested_blocked_earlier"
        elif own:
            status = "pass"
            passed.append(label)
        else:
            status = "fail"
            blocked = True
        rows.append({"label": label, "own": own, "status": status})
    return passed, rows


CASES = [
    ("first fails, second would pass alone", ["A", "B"],
     {"A": {"included": True, "delta_rho": 0.05, "delta_rho_within": 0.1,
            "holm": {"lo": -0.02, "hi": 0.15}},
      "B": {"included": True, "delta_rho": 0.20, "delta_rho_within": 0.1,
            "holm": {"lo": 0.05, "hi": 0.35}}},
     [], "B"),

    ("both pass in order", ["A", "B"],
     {"A": {"included": True, "delta_rho": 0.20, "delta_rho_within": 0.1,
            "holm": {"lo": 0.05, "hi": 0.35}},
      "B": {"included": True, "delta_rho": 0.18, "delta_rho_within": 0.1,
            "holm": {"lo": 0.02, "hi": 0.30}}},
     ["A", "B"], None),

    ("first passes, second fails on delta", ["A", "B"],
     {"A": {"included": True, "delta_rho": 0.20, "delta_rho_within": 0.1,
            "holm": {"lo": 0.05, "hi": 0.35}},
      "B": {"included": True, "delta_rho": 0.05, "delta_rho_within": 0.1,
            "holm": {"lo": 0.01, "hi": 0.12}}},
     ["A"], None),

    # a state-internal Delta-rho_w <= 0 fails the event itself; it is not "blocked by
    # an earlier event", so the expected status is fail with nothing blocked.  This is
    # section 5.7's separate requirement that Delta-rho_w be positive, not the step-down.
    ("within <= 0 fails on its own, not via blocking", ["A"],
     {"A": {"included": True, "delta_rho": 0.30, "delta_rho_within": -0.01,
            "holm": {"lo": 0.10, "hi": 0.45}}},
     [], None),
]


def main():
    ok = True
    for name, ordered, events, expected_passed, expect_blocked in CASES:
        passed, rows = decide(ordered, events)
        blocked_labels = [r["label"] for r in rows if r["status"] == "not_tested_blocked_earlier"]
        good = passed == expected_passed
        if expect_blocked:
            good = good and expect_blocked in blocked_labels
        if not good:
            ok = False
        print(f"{'OK  ' if good else 'FAIL'}  {name}")
        for row in rows:
            print(f"        {row['label']}: own_interval_passes={row['own']}  -> {row['status']}")
        print(f"        passed={passed}  blocked={blocked_labels}  (expected {expected_passed})")

    print()
    print("the first case is the one that separates step-down from independent testing:")
    print("B's own interval passes, but A failed first, so B must not count.")
    out = {"cases": len(CASES), "pass": ok}
    (HERE / "holm_stepdown_drill.json").write_text(
        json.dumps(out, indent=1) + "\n", encoding="utf-8")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
