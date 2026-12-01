"""Which prefix directory holds the groups the r=0 runs were collected from?

Every candidate HDF5 embeds its `prefix.actions_file`.  Collect the set of
embedded prefix directories and check which of them still exist and cover the
M-layer sample.  Read-only.
"""
import collections
import json
from pathlib import Path

import h5py

CANDIDATES = Path("/home/Data3/duankaidi/WAMFailureRoutes/headroom_event_chain_20261123/"
                  "stage0/candidates.json")
index = json.loads(CANDIDATES.read_text())

dirs = collections.Counter()
missing_groups = collections.Counter()
for row in index:
    with h5py.File(row["raw"]["path"], "r") as handle:
        meta = json.loads(handle.attrs["metadata"])
    prefix = meta["prefix"]
    directory = str(Path(prefix["actions_file"]).parent)
    dirs[directory] += 1
    if not Path(prefix["actions_file"]).exists():
        missing_groups[directory] += 1

print("distinct embedded prefix directories:", len(dirs))
for directory, count in dirs.most_common():
    exists = Path(directory).exists()
    files = len(list(Path(directory).glob("*.json"))) if exists else 0
    missing = missing_groups.get(directory, 0)
    print(f"  {count:5d} candidates  json={files:3d}  missing_npz={missing:4d}  exists={exists}")
    print(f"          {directory}")
