"""How are the two collection protocols distributed across states and layers? (read-only)"""
import collections
import json
from pathlib import Path

import h5py

CANDIDATES = Path("/home/Data3/duankaidi/WAMFailureRoutes/headroom_event_chain_20261123/"
                  "stage0/candidates.json")
PROTOCOL = Path("/home/Data3/duankaidi/WAMFailureRoutes/headroom_event_chain_20261123/"
                "stage1/protocol.json")

index = json.loads(CANDIDATES.read_text())
protocol = json.loads(PROTOCOL.read_text())
order = {layer: protocol["order"][layer][:protocol["default_sample"][
    {"M": "n_M", "F": "n_F", "S": "n_S"}[layer]]] for layer in ("M", "F", "S")}

by_state = collections.defaultdict(set)
per_file = {}
for row in index:
    with h5py.File(row["raw"]["path"], "r") as handle:
        meta = json.loads(handle.attrs["metadata"])
    by_state[row["state_id"]].add(meta["protocol_sha256"])
    per_file[row["candidate_id"]] = meta["protocol_sha256"]

counts = collections.Counter(len(v) for v in by_state.values())
print("states by number of distinct protocol hashes:", dict(counts))
mixed = [s for s, v in by_state.items() if len(v) > 1]
print("states with both protocols:", len(mixed))

hash_counts = collections.Counter(per_file.values())
print("candidates per protocol hash:")
for sha, count in hash_counts.items():
    print(f"  {sha[:16]}  {count}")

labels = {}
for row in index:
    labels.setdefault(row["state_id"], []).append(row["success"])
layer_of = {}
for state_id, flags in labels.items():
    k = sum(flags)
    layer_of[state_id] = "F" if k == 0 else ("S" if k == 4 else "M")

print("\nsampled states and their protocol:")
for layer in ("M", "F", "S"):
    states = order[layer]
    tally = collections.Counter()
    for s in states:
        hashes = sorted(by_state.get(s, {"missing"}))
        tally["both" if len(hashes) > 1 else hashes[0][:16]] += 1
    print(f"  {layer} (n={len(states)}): {dict(tally)}")

print("\nall states by layer and protocol:")
for layer in ("M", "F", "S"):
    tally = collections.Counter()
    for state_id, hashes in by_state.items():
        if layer_of[state_id] != layer:
            continue
        tally["both" if len(hashes) > 1 else sorted(hashes)[0][:16]] += 1
    print(f"  {layer}: {dict(tally)}")
