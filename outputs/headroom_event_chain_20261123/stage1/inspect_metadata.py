"""What does the run metadata actually contain?"""
import json
import sys
from collections import Counter
from pathlib import Path

import h5py

HERE = Path("/home/Data3/duankaidi/WAMFailureRoutes/headroom_event_chain_20261123/stage1")


def main():
    runs = sorted((HERE / "runs").glob("*/r*/*_rep*.hdf5"))
    if not runs:
        print("no runs")
        return
    keys = Counter()
    sample = None
    reps = Counter()
    for path in runs:
        with h5py.File(path, "r") as handle:
            meta = json.loads(handle.attrs["metadata"])
        for k in meta:
            keys[k] += 1
        reps[meta.get("repetition")] += 1
        if sample is None:
            sample = (path.name, meta)
    print(f"runs: {len(runs)}")
    print(f"reps present: {dict(sorted(reps.items(), key=lambda kv: (kv[0] is None, kv[0])))}")
    print("\nmetadata keys:")
    for k, n in keys.most_common():
        print(f"  {k:28s} {n}")
    print("\nsample metadata:")
    name, meta = sample
    print(f"  file: {name}")
    for k, v in meta.items():
        text = str(v)
        print(f"  {k:28s} {text[:110]}")


if __name__ == "__main__":
    main()
