import json
from pathlib import Path

import h5py
import numpy as np

CANDIDATES = Path("/home/Data3/duankaidi/WAMFailureRoutes/headroom_event_chain_20261123/"
                  "stage0/candidates.json")
index = json.loads(CANDIDATES.read_text())
seen = set()
for row in index:
    with h5py.File(row["raw"]["path"], "r") as handle:
        meta = json.loads(handle.attrs["metadata"])
    path = Path(meta["prefix"]["actions_file"])
    key = str(path)
    if key in seen:
        continue
    seen.add(key)
    with np.load(path) as data:
        print(path.name, "files:", sorted(data.files),
              {name: data[name].shape for name in data.files})
    if len(seen) >= 3:
        break
print("distinct prefix files seen:", len(seen))
