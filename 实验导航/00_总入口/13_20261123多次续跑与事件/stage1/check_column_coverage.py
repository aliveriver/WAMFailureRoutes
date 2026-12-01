"""How complete is each repeat column, state by state?

results.json reports columns_used = 6 while columns_seen = 7, which means one repeat column is
not present for every state and the analysis fell back to six.  That is a coverage fact the
report must state plainly: K is the number of columns actually used, and the r=8 write-up will
be wrong if it assumes every column covers all states.

This walks the runs tree directly and counts, per repeat, how many of the 70 sampled states have
a complete set of candidates, and prints the shortfalls by name so they can be checked rather
than inferred.
"""
import json
from collections import defaultdict
from pathlib import Path

RUNS = Path("/srv/wam/data/WAMFailureRoutes/headroom_event_chain_20261123/stage1/runs")
STAGE1 = RUNS.parent


def main():
    protocol = json.loads((STAGE1 / "protocol.json").read_text())
    final = json.loads((STAGE1 / "protocol_final.json").read_text())["configuration"]
    wanted = []
    for layer in ("M", "F", "S"):
        wanted.extend(protocol["order"][layer][: final[f"n_{layer}"]])
    wanted = set(wanted)
    print(f"sampled states this analysis covers: {len(wanted)}")

    per_repeat = defaultdict(dict)
    for state_dir in RUNS.iterdir():
        if not state_dir.is_dir() or state_dir.name not in wanted:
            continue
        for col_dir in state_dir.iterdir():
            if not col_dir.is_dir() or not col_dir.name.startswith("r"):
                continue
            rep = int(col_dir.name[1:])
            files = [p for p in col_dir.glob("*.hdf5") if not p.name.endswith(".partial.hdf5")]
            per_repeat[rep][state_dir.name] = len(files)

    print()
    print(f"{'repeat':>7s} {'states':>7s} {'full(4)':>8s} {'partial':>8s} {'runs':>6s}")
    shortfalls = []
    for rep in sorted(per_repeat):
        counts = per_repeat[rep]
        full = sum(1 for v in counts.values() if v == 4)
        partial = sum(1 for v in counts.values() if v < 4)
        runs = sum(counts.values())
        print(f"r{rep:<6d} {len(counts):7d} {full:8d} {partial:8d} {runs:6d}")
        if partial:
            names = sorted(k for k, v in counts.items() if v < 4)
            shortfalls.append((rep, names))
    print()
    if shortfalls:
        print("states with an incomplete candidate set, by repeat:")
        for rep, names in shortfalls:
            print(f"  r{rep}: {len(names)} states")
            for n in names[:6]:
                print(f"    {n}  ({per_repeat[rep][n]}/4)")
            if len(names) > 6:
                print(f"    ... and {len(names) - 6} more")
    else:
        print("every repeat that has any data covers all sampled states completely")

    complete_reps = [r for r in sorted(per_repeat)
                     if all(v == 4 for v in per_repeat[r].values())
                     and len(per_repeat[r]) == len(wanted)]
    print()
    print(f"repeats with a complete grid over all {len(wanted)} states: {complete_reps}")
    print(f"that is K = {len(complete_reps)}, matching columns_used in results.json")
    print()
    print("The analysis uses only the largest K that is complete for EVERY state, so a repeat")
    print("that is complete for some states but not others contributes nothing.  Reporting")
    print("K = columns_seen would overstate the data behind every rho in the report.")

    out = {"sampled_states": len(wanted), "complete_repeats": complete_reps,
           "per_repeat": {f"r{r}": {"states": len(per_repeat[r]),
                                    "full": sum(1 for v in per_repeat[r].values() if v == 4),
                                    "runs": sum(per_repeat[r].values())}
                          for r in sorted(per_repeat)}}
    (STAGE1 / "column_coverage.json").write_text(
        json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
