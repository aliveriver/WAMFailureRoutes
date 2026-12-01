"""What metadata does a run file actually carry?

The ledger rebuild found zero runs with a start/finish timestamp, so GPU-busy time cannot be
summed from the data.  Before writing that down as a limitation, check what IS stored: if the
collector wrote a wall-clock duration under some other name, the ledger can use it and the
limitation disappears.
"""
import h5py
from pathlib import Path

HERE = Path("/srv/wam/data/WAMFailureRoutes/headroom_event_chain_20261123/stage1")
runs = sorted(p for p in (HERE / "runs").glob("*/r*/*_rep*.hdf5")
              if not p.name.endswith(".partial.hdf5"))
print("sample:", runs[0].name)
with h5py.File(runs[0], "r") as f:
    print("root attrs :", list(f.attrs.keys()))
    print("root groups:", list(f.keys()))
    for k in f.attrs:
        print(f"  {k} = {str(f.attrs[k])[:140]}")
    if "meta" in f:
        print("meta attrs :", list(f["meta"].attrs.keys()))
        for k in f["meta"].attrs:
            print(f"  meta/{k} = {str(f['meta'].attrs[k])[:140]}")
    for grp in f:
        if grp in ("truth", "actions", "meta"):
            continue
        print(f"group {grp} attrs:", list(f[grp].attrs.keys()))

print()
print("also check whether the collector recorded timing anywhere")
src = (HERE / "repeated_continuation.py").read_text(encoding="utf-8")
for token in ("time.time", "perf_counter", "started_at", "finished_at", "elapsed",
              "duration", "seconds", "wall"):
    if token in src:
        lines = [l.strip() for l in src.splitlines() if token in l]
        print(f"  {token}: {len(lines)} occurrence(s), e.g. {lines[0][:100]}")
