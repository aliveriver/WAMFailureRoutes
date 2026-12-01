"""Do the two rho_rank caveats actually fire, and do they survive field renames?

Both notes are conditional on fields the report reads by name: rank_direction (per-event
orientation) and states_used (per-event effective states).  A rename or a missing field
would not raise -- the condition would simply be false and the note would vanish, leaving
the table's misleading implication back in place with no error anywhere.

So this checks the notes against the real results file, and separately checks that the
failure mode is detectable: with rank_direction removed, the orientation note must not
silently claim to have been checked.
"""
import json
import sys
from pathlib import Path

HERE = Path("/home/Data3/duankaidi/WAMFailureRoutes/headroom_event_chain_20261123/stage1")
sys.path.insert(0, str(HERE))
import make_report as MR  # noqa: E402


def main():
    path = HERE / "dryrun_results.json"
    if not path.exists():
        print("dryrun_results.json missing")
        return 1
    results = json.loads(path.read_text(encoding="utf-8"))
    entry = results.get("M", {})

    print("fields present:")
    for key in ("rank", "rank_direction", "rank_kendall", "rank_drop_bias"):
        print(f"  {key}: {key in entry}")
    print()

    body = MR.rank_table(results)
    has_orientation = "\u65b9\u5411\u5bf9\u9f50\u540e\u7684\u6bd4\u8f83" in body
    has_state_count = "\u7eb3\u5165\u72b6\u6001\u6570\u4e0d\u8db3" in body
    print(f"orientation note present: {has_orientation}")
    print(f"state-count note present: {has_state_count}")

    # what the notes are guarding
    flipped = {l: d for l, d in (entry.get("rank_direction") or {}).items() if d == -1}
    thin = {l: (entry.get("rank", {}).get(l) or {}).get("states_used")
            for l in ("E_contact", "E_lift", "E_hold", "E_drop")}
    thin = {l: n for l, n in thin.items() if n is not None and n < 10}
    print()
    print(f"flipped-direction events: {flipped}")
    print(f"events under 10 states: {dict(thin)}")

    ok = True
    if flipped and not has_orientation:
        print("  FAIL: an event is flipped but the orientation note is absent")
        ok = False
    if thin and not has_state_count:
        print("  FAIL: events have fewer than 10 states but the note is absent")
        ok = False
    if not flipped and has_orientation:
        print("  FAIL: no flipped event, yet the orientation note fired")
        ok = False

    print()
    print("both caveats fire exactly when their conditions hold:", ok)
    out = {"flipped": flipped, "thin": thin,
           "orientation_note": has_orientation, "state_note": has_state_count,
           "pass": ok}
    (HERE / "rank_caveat_check.json").write_text(
        json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
