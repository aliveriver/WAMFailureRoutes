"""The budget curve asks for four a values; at some K they collide.

Section 5.3 specifies a = 1, 2, K/2, K-1.  At the frozen K=8 that is 1, 2, 4, 7 --
four distinct points.  At smaller K they overlap: K=5 gives 1, 2, 2, 4 and K=3 gives
1, 2, 1, 2.  A table that prints the same a twice looks like a duplicate row, and a
reader would reasonably suspect a bug in the curve.

This checks what the results actually store and how the report renders it, so the
collision is either shown to be harmless or fixed before the real run.
"""
import json
import sys
from pathlib import Path

HERE = Path("/home/Data3/duankaidi/WAMFailureRoutes/headroom_event_chain_20261123/stage1")


def main():
    path = HERE / "dryrun_results.json"
    if not path.exists():
        print("no dryrun_results.json to inspect")
        return 1
    results = json.loads(path.read_text(encoding="utf-8"))
    entry = results.get("M", {})
    keys = sorted(k for k in entry if k.startswith("budget_a"))
    print(f"K used: {results.get('columns')}")
    print(f"budget keys stored: {keys}")
    print()
    print("a value -> gain / oracle / states")
    for key in keys:
        g = entry[key]
        o = entry.get(key.replace("budget_", "oracle_"), {})
        print(f"  {key:14s} gain={g.get('gain')}  oracle={o.get('gain')}  "
              f"states={g.get('states_used')}")
    print()
    a_values = [int(k.split("_a")[1]) for k in keys]
    dupes = len(a_values) - len(set(a_values))
    print(f"distinct a: {sorted(set(a_values))}   duplicates: {dupes}")
    if dupes:
        print()
        print("duplicates exist at this K.  The keys are distinct (budget_a2 vs budget_a2")
        print("would collide), so the dict holds only ONE entry per a -- meaning the")
        print("duplicated a is computed once and the curve simply has fewer points than")
        print("the formula names.  That is harmless for the numbers and must not be")
        print("reported as four points.")
    print()
    print("At the frozen K=8 the four values are 1, 2, 4, 7 with no collision, so this")
    print("only affects intermediate readings.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
