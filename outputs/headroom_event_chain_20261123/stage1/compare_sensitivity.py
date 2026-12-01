"""Compare the dry-run M-layer sensitivity with the full-tree value.

The report rendered top2_share as 0.0% and drop_until_fail as 1, while the same function
applied to the local dryrun_results.json gives 75.0% and 2.  Either the two files differ or
one path is stale, so this prints the stored numbers from both trees side by side.
"""
import json
import sys
from pathlib import Path

HERE = Path("/home/Data3/duankaidi/WAMFailureRoutes/headroom_event_chain_20261123/stage1")


def show(path, label):
    if not path.exists():
        print(f"{label}: missing {path}")
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    m = data.get("M", {})
    head = m.get("headroom") or {}
    sens = m.get("headroom_sensitivity")
    print(f"{label}:")
    print(f"  OL={head.get('OL')}  used={head.get('states_used')}  "
          f"expected={head.get('states_expected')}")
    print(f"  sensitivity={json.dumps(sens, ensure_ascii=False)}")
    return sens


def main():
    a = show(HERE / "dryrun_results.json", "dryrun_results.json")
    b = show(HERE / "results_k5.json", "results_k5.json")
    print()
    if a and b and a != b:
        print("the two files disagree, so the dryrun chain computes a different subset")
        print("than the full-tree analysis -- expected, since dryrun_chain.py limits runs")
    elif a and b:
        print("the two files agree")
    else:
        print("one file missing; cannot compare")
    return 0


if __name__ == "__main__":
    sys.exit(main())
