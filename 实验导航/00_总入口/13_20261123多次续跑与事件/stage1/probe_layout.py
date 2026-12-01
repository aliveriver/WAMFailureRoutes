"""Where are the run files, exactly?

rebuild_ledger.py found 1306 runs with the glob '*/r*/*_rep*.hdf5' under stage1, while the
probe with the identical pattern found none -- same pattern, different result, which means one
of the two paths is not what I think it is.  Rather than guess, print the directory shape.
"""
from pathlib import Path

HERE = Path("/srv/wam/data/WAMFailureRoutes/headroom_event_chain_20261123/stage1")
print("stage1 exists:", HERE.exists())
runs_dir = HERE / "runs"
print("runs dir exists:", runs_dir.exists())

if runs_dir.exists():
    children = sorted(runs_dir.iterdir())
    print(f"entries under runs/: {len(children)}")
    for c in children[:4]:
        print(f"  {c.name}  is_dir={c.is_dir()}")
    # walk two levels to see the real layout
    for c in children[:1]:
        if c.is_dir():
            subs = sorted(c.iterdir())
            print(f"  under {c.name}: {[s.name for s in subs][:5]}")
            for s in subs[:1]:
                if s.is_dir():
                    files = sorted(s.iterdir())[:3]
                    print(f"    under {s.name}: {[f.name for f in files]}")

print()
for pattern in ("*/r*/*_rep*.hdf5", "**/*_rep*.hdf5", "*/*/*.hdf5"):
    hits = [p for p in runs_dir.glob(pattern) if not p.name.endswith(".partial.hdf5")]
    print(f"glob {pattern!r:28s} -> {len(hits)} files")
