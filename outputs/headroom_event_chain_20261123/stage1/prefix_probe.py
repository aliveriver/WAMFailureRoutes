import json
from pathlib import Path

import h5py

index = json.loads(Path("/home/Data3/duankaidi/WAMFailureRoutes/headroom_event_chain_20261123/"
                        "stage0/candidates.json").read_text())
row = index[0]
with h5py.File(row["raw"]["path"], "r") as handle:
    meta = json.loads(handle.attrs["metadata"])
prefix = meta["prefix"]
print("prefix keys:", sorted(prefix))
print("identity:", json.dumps(prefix.get("identity", {}), indent=1))
print("actions_file:", prefix.get("actions_file"))
print("actions_sha256:", prefix.get("actions_sha256"))
print("steps:", prefix.get("steps"))
print("available_steps:", prefix.get("available_steps"))
print("collection_sha256 in identity:",
      prefix.get("identity", {}).get("collection_sha256"))
path = Path(prefix["actions_file"])
print("actions file exists:", path.exists())
