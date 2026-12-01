"""What does headroom_table actually pass to concentration_note?

Same JSON, same code, yet the rendered share is 0.0% where the file's own field says 0.75.
Rather than keep reasoning about it, this prints the exact objects the report builds.
"""
import json
import sys
from pathlib import Path

HERE = Path("/home/Data3/duankaidi/WAMFailureRoutes/headroom_event_chain_20261123/stage1")
sys.path.insert(0, str(HERE))
import make_report as MR  # noqa: E402


def main():
    results = json.loads((HERE / "dryrun_results.json").read_text(encoding="utf-8"))
    entry = results.get("M") or {}
    print("results['M'] keys:", sorted(entry.keys())[:14])
    head = entry.get("headroom") or {}
    sens = entry.get("headroom_sensitivity")
    print()
    print("head passed in:", json.dumps({k: head.get(k) for k in
                                        ("OL", "states_used", "states_expected")},
                                       ensure_ascii=False))
    print("sensitivity passed in:", json.dumps(sens, ensure_ascii=False))
    print()
    print("concentration_note output:")
    print(MR.concentration_note(head, sens))
    print()
    print("is the same dict the one the table iterates?",
          MR.headroom_table(results) is not None)
    # show exactly which line of the rendered table carries the note
    body = MR.headroom_table(results)
    for line in body.splitlines():
        if "集中度" in line:
            print("rendered:", line[:200])
    return 0


if __name__ == "__main__":
    sys.exit(main())
