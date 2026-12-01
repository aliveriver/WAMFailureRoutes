"""Check B without reading outcomes: same-column displacement and seed response."""
import argparse
import json
from pathlib import Path

import h5py
import numpy as np

from common import add_stage1, frozen_inputs, write_json
from offsets import AXES
from validate_stage2_complete import PHYSICAL, inventory, manifest_rows, phase_sets, require_cells, verify_native

add_stage1()
from events import load_trace


def exact(left, right):
    return left.shape == right.shape and left.dtype == right.dtype and (
        np.array_equal(left, right) if left.dtype.kind == "O" else left.tobytes() == right.tobytes())


def compare_prefix(left_path, right_path, *, count=17):
    with h5py.File(left_path, "r") as left, h5py.File(right_path, "r") as right:
        difference = []
        for field in PHYSICAL:
            first, second = left[f"truth/{field}"][:count], right[f"truth/{field}"][:count]
            if not exact(first, second):
                frame = next(frame for frame in range(count) if not exact(first[frame:frame + 1], second[frame:frame + 1]))
                difference.append({"field": field, "first_frame": frame})
        return difference


def check_physical(chain, manifest, index, paths, protocol_sha):
    keys = phase_sets(manifest, index)["B"]
    require_cells(keys, paths, index, exact=True)
    signed, pairs, files = [], [], []
    for state, slot, repetition in sorted(keys):
        key = state, slot, repetition
        row, path = index[key], paths[key]
        native = verify_native(chain, index[state, 0, repetition])
        load_trace(path)
        restore = compare_prefix(path, native, count=1)
        if restore:
            raise ValueError(f"different restored frame {key}: {path}, {native}: {restore}")
        axis_name, axis = AXES[slot - 1]
        with h5py.File(path, "r") as offset_file, h5py.File(native, "r") as native_file:
            offset_position = offset_file["truth/proprio"][16, 2:5]
            native_position = native_file["truth/proprio"][16, 2:5]
            rotation = np.asarray(json.loads(offset_file.attrs["metadata"])["robot_base_to_world_rotation"])
        if rotation.shape != (3, 3) or not np.allclose(rotation.T @ rotation, np.eye(3), rtol=0, atol=1e-10):
            raise ValueError(f"invalid robot-base transform {key}: {path}")
        difference = offset_position - native_position
        cm = float((rotation @ axis) @ difference * 100)
        if not np.isfinite(cm):
            raise ValueError(f"nonfinite displacement {key}: {path}")
        files.append({"cell": list(key), "path": str(path), "native": str(native), "axis": axis_name,
                      "difference_world_xyz_cm": (100 * difference).tolist(), "length_cm": float(np.linalg.norm(difference) * 100),
                      "signed_cm": cm, "predicted_cm": row["signed_linear_prediction_m"] * 100})
        signed.append(cm)
        if repetition == 2:
            first = paths[state, slot, 1]
            prefix_diff = compare_prefix(first, path)
            with h5py.File(first, "r") as left, h5py.File(path, "r") as right:
                later = [field for field in PHYSICAL if not exact(left[f"truth/{field}"][17:], right[f"truth/{field}"][17:])]
                actions_differ = not exact(left["actions/full_executed"][16:], right["actions/full_executed"][16:])
            pairs.append({"state_id": state, "offset_slot": slot, "r1_path": str(first), "r2_path": str(path),
                          "prefix_differences": prefix_diff, "post_16_physical_fields_differ": later,
                          "post_16_actions_differ": actions_differ})
    median = float(np.median(signed))
    median_by_axis = {axis: float(np.median([row["signed_cm"] for row in files if row["axis"][0] == axis])) for axis in "xyz"}
    prefix_ok = all(not row["prefix_differences"] for row in pairs)
    sensitive = sum(bool(row["post_16_physical_fields_differ"]) for row in pairs)
    displacement_ok = 3.5 <= median <= 6.5
    status = ("prefix_nondeterministic" if not prefix_ok else "seed_insensitive" if sensitive == 0 else
              "displacement_outside_window" if not displacement_ok else "pass")
    return {"status": status, "protocol_sha256": protocol_sha, "states": manifest["check_states"], "offset_units": len(keys),
            "event_reader_loadable": True, "outcomes_inspected": False, "signed_displacement_median_cm": median,
            "signed_displacement_by_axis_median_cm": median_by_axis, "signed_displacement_window_cm": [3.5, 6.5],
            "displacement_ok": displacement_ok, "prefix_bitwise_equal": prefix_ok,
            "seed_sensitive_pairs": sensitive, "pairs_expected": len(pairs), "pairs": pairs, "cells": files}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chain", type=Path, required=True)
    parser.add_argument("--recal", action="store_true")
    args = parser.parse_args()
    chain = args.chain.resolve()
    _, manifest, digest = frozen_inputs(chain, args.recal)
    index = manifest_rows(chain, manifest)
    paths = inventory(chain, manifest, index, digest, digest=True)
    result = check_physical(chain, manifest, index, paths, digest)
    write_json(chain / "stage2" / ("physical_B_recal.json" if args.recal else "physical_B.json"), result)
    print(result["status"], result["signed_displacement_median_cm"], result["seed_sensitive_pairs"], flush=True)
    return 0 if result["status"] == "pass" else 2


if __name__ == "__main__":
    raise SystemExit(main())
