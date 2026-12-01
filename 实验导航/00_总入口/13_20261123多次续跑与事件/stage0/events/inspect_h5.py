"""Read-only inspection of one committed LIBERO-Spatial candidate HDF5.

Prints groups/datasets/shapes/dtypes, metadata keys and a few physical rows.
Usage: python inspect_h5.py <path.hdf5>
"""
import json
import sys

import h5py
import numpy as np


def walk(node, prefix=""):
    for key in node:
        item = node[key]
        if isinstance(item, h5py.Group):
            walk(item, prefix + key + "/")
        else:
            print(f"{prefix}{key}: shape={item.shape} dtype={item.dtype}")


def main(path):
    with h5py.File(path, "r") as handle:
        print("== datasets ==")
        walk(handle)
        print("== root attrs ==")
        for key, value in handle.attrs.items():
            print(key, type(value))
        meta = json.loads(handle.attrs["metadata"])
        print("== metadata keys ==")
        for key in sorted(meta):
            text = json.dumps(meta[key], ensure_ascii=False)
            print(f"{key}: {text[:300]}")
        print("== arrays ==")
        contacts = handle["truth/finger_contacts"][:]
        pose = handle["truth/object_pose"][:]
        actions = handle["actions/full_executed"][:]
        success = handle["truth/success"][:]
        done = handle["truth/done"][:]
        print("finger_contacts", contacts.shape, contacts.dtype, "any", contacts.any(axis=0))
        print("object_pose", pose.shape, "z range", pose[:, 2].min(), pose[:, 2].max())
        print("full_executed", actions.shape, "gripper channel unique", np.unique(actions[:, 6])[:10])
        print("success any", bool(success.any()), "first", int(np.argmax(success)) + 1 if success.any() else None)
        print("done any", bool(done.any()), "termination", meta.get("termination"), "steps", meta.get("steps"))
        print("proprio shape", handle["truth/proprio"].shape)
        print("image_steps", handle["truth/image_steps"][:].tolist()[:20])


if __name__ == "__main__":
    main(sys.argv[1])
