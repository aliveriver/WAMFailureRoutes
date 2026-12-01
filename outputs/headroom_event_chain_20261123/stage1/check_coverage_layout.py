"""Per-state, per-repetition coverage: is a column really missing, or just mis-globbed?

The rho check reported that 20 of 30 M states have only one column on disk, which
would mean the 280 finished r=4 files are not a complete column at all.  Before
believing that, look at the directory layout and count files per (state, rep) —
a path-pattern problem and a genuinely missing column look identical through
glob() alone.
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path("/home/Data3/duankaidi/WAMFailureRoutes/headroom_event_chain_20261123/stage1")
sys.path.insert(0, str(HERE))


def main():
    runs = HERE / "runs"
    entries = sorted(p for p in runs.iterdir() if p.is_dir())
    print(f"state directories: {len(entries)}")
    if entries:
        print(f"  example: {entries[0].name}")
        for child in sorted(entries[0].iterdir())[:6]:
            kind = "dir" if child.is_dir() else "file"
            print(f"    {kind} {child.name}")

    # walk whatever the layout is and tabulate (state, rep) -> file count
    per_state_rep = defaultdict(Counter)
    layouts = Counter()
    for entry in entries:
        for path in entry.rglob("*.hdf5"):
            parts = path.relative_to(entry).parts
            layouts[len(parts)] += 1
            # the rep is the r<N> component if present, else from metadata later
            rep = next((p for p in parts if p.startswith("r") and p[1:].isdigit()), None)
            per_state_rep[entry.name][rep] += 1
    print(f"\nrelative depths seen: {dict(layouts)}")

    print("\nfirst 8 states, files per rep:")
    for state in sorted(per_state_rep)[:8]:
        row = per_state_rep[state]
        print(f"  {state[:20]:22s} " + "  ".join(f"{k}={v}" for k, v in sorted(row.items(), key=lambda kv: str(kv[0]))))

    reps = Counter()
    for row in per_state_rep.values():
        reps[len(row)] += 1
    print(f"\nstates by number of distinct reps present: {dict(sorted(reps.items()))}")

    totals = Counter()
    for row in per_state_rep.values():
        for rep, n in row.items():
            totals[rep] += n
    print(f"files per rep overall: {dict(sorted(totals.items(), key=lambda kv: str(kv[0])))}")

    out = {"states": len(entries),
           "depths": dict(layouts),
           "states_by_rep_count": dict(reps),
           "files_per_rep": {str(k): v for k, v in totals.items()}}
    (HERE / "coverage_layout.json").write_text(
        json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
