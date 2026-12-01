"""Validate physical offset files and native reuse by exact (state, slot, r)."""
import argparse
import json
from pathlib import Path
import tempfile

import h5py
import numpy as np

from common import block_sha, cell, check_order, frozen_inputs, read_json, seed_for, sha, state_prefix, write_json

PHYSICAL = ("sim_state", "proprio", "object_pose", "finger_contacts", "controller_json")
PHASES = ("B", "C", "D", "E")


def manifest_rows(chain, manifest):
    layers = state_prefix(chain)
    if manifest["layers"] != layers or manifest["candidate_count"] != 7:
        raise ValueError(f"manifest disagrees with frozen native prefixes: {chain / 'stage2'}")
    order = sorted(layers["M"], key=check_order)[:2]
    if manifest["check_states"] != [{"state_id": state, "sha256": check_order(state)} for state in order]:
        raise ValueError(f"manifest check states are not the first two hashes: {chain / 'stage2'}")
    expected = {layer: {(state, slot, rep) for state in states for slot in range(7) for rep in range(1, 9)}
                for layer, states in layers.items()}
    run_root = chain / "stage2" / manifest["run_dir"]
    if manifest["run_dir"] not in ("runs", "runs_kappa_recal"):
        raise ValueError(f"illegal run directory {run_root}")
    index = {}
    for row in manifest["entries"] + manifest["extension_entries"]:
        key = cell(row)
        state, slot, rep = key
        path = chain / row["expected_path"]
        if (type(slot) is not int or type(rep) is not int or key not in expected[row["layer"]]
                or row["seed"] != seed_for(row["source_group"], row["decision_step"], row["decision_step"] + 16, rep)):
            raise ValueError(f"illegal manifest cell {key}: {path}")
        if key in index:
            raise ValueError(f"duplicate manifest key {key}: {index[key]['expected_path']}, {path}")
        if slot != 0:
            filename = f"{row['candidate_id']}_off{slot}_rep{rep}.hdf5"
            if path != run_root / state / f"r{rep}" / filename:
                raise ValueError(f"illegal offset path for {key}: {path}")
        elif path.parent != chain / "stage1/runs" / state / f"r{rep}":
            raise ValueError(f"illegal native reuse path for {key}: {path}")
        index[key] = row
    all_expected = set.union(*expected.values())
    if index.keys() != all_expected:
        raise ValueError(f"manifest missing/extra cells {sorted(index.keys() ^ all_expected)}: {chain / 'stage2'}")
    if [row["layer"] for row in manifest["entries"]] != ["M"] * 1680:
        raise ValueError("manifest mixes required M rows with optional F/S rows")
    return index


def phase_sets(manifest, index):
    states = {row["state_id"] for row in manifest["check_states"]}
    all_m = {key for key, row in index.items() if row["layer"] == "M" and key[1]}
    physical = {key for key in all_m if key[0] in states and key[2] in (1, 2)}
    screen = {key for key in all_m if key[2] == 1}
    extension = {key for key, row in index.items() if row["layer"] in ("F", "S") and key[1]}
    expected = {"B": physical, "C": screen - physical, "D": all_m - (physical | screen), "E": extension}
    if [len(expected[phase]) for phase in PHASES] != [24, 168, 1248, 1920]:
        raise ValueError("the frozen B/C/D/E set differences have incorrect cardinalities")
    return expected


def check_seed(metadata, row, path):
    decision = row["decision_step"]
    queries = [{"absolute_step": decision + relative,
                "seed": seed_for(row["source_group"], decision, decision + relative, row["repetition"])}
               for relative in range(16, metadata["steps"], 16)]
    if not queries or metadata["continuation"] != queries or metadata["seed"] != row["seed"]:
        raise ValueError(f"continuation seeds or absolute steps mismatch {cell(row)}: {path}")


def verify_native(chain, row):
    key = cell(row)
    path = chain / row["expected_path"]
    if not path.is_file():
        raise FileNotFoundError(f"missing native reuse {key}: {path}")
    try:
        with h5py.File(path, "r") as handle:
            metadata = json.loads(handle.attrs["metadata"])
            identity = (metadata["state_id"], metadata["candidate_slot"], metadata["repetition"])
            if (identity != key or metadata["candidate_id"] != row["candidate_id"] or metadata["source_group"] != row["source_group"]
                    or metadata["decision_step"] != row["decision_step"] or path.name != f"{metadata['repeat_id']}.hdf5"
                    or block_sha(handle["actions/executed_actions"][:]) != row["block_sha256"]):
                raise ValueError(f"unexpected native identity/block {identity}")
            check_seed(metadata, row, path)
    except (OSError, KeyError, TypeError, ValueError, IndexError) as error:
        raise ValueError(f"invalid native reuse {key}: {path}: {error}") from error
    return path


def offset_metadata(path):
    try:
        with h5py.File(path, "r") as handle:
            metadata = json.loads(handle.attrs["metadata"])
        key = (metadata["state_id"], metadata["offset_slot"], metadata["repetition"])
        if not isinstance(key[0], str) or type(key[1]) is not int or type(key[2]) is not int:
            raise ValueError(f"illegal key {key!r}")
    except (OSError, KeyError, TypeError, ValueError) as error:
        raise ValueError(f"cannot parse offset identity (state/slot/r in filename): {path}: {error}") from error
    return key, metadata


def verify_offset(path, row, protocol_sha, metadata, *, digest=False):
    key = cell(row)
    try:
        side = read_json(path.with_suffix(".json"))
        if (any(metadata[field] != row[field] for field in ("state_id", "source_group", "decision_step", "partition",
                                                              "candidate_id", "offset_slot", "repetition", "block_sha256"))
                or metadata["candidate_slot"] != 0 or metadata["stage2_protocol_sha256"] != protocol_sha
                or f"{metadata['repeat_id']}.hdf5" != path.name or metadata["steps"] != 220 - row["decision_step"]
                or metadata["termination"] != "horizon" or metadata["restoration"] != "fresh_environment_exact_prefix_replay"
                or metadata["native_slot0_reference"] != row["native_slot0_reference"]
                or metadata["restore_frame0_equal"] is not True):
            raise ValueError("metadata differs from frozen row, restoration, horizon or protocol")
        check_seed(metadata, row, path)
        if (side["bytes"] != path.stat().st_size or side["data_file"] != str(path)
                or any(side[field] != value for field, value in metadata.items())
                or (digest and side["data_sha256"] != sha(path))):
            raise ValueError("sidecar/data evidence mismatch")
        with h5py.File(path, "r") as handle:
            steps = metadata["steps"]
            actions = handle["actions/full_executed"]
            raw_block = handle["actions/executed_actions"][:]
            if (actions.shape != (steps, 7) or raw_block.shape != (16, 7)
                    or block_sha(raw_block) != row["block_sha256"] or block_sha(actions[:16]) != row["block_sha256"]
                    or handle["actions/prefix"].shape != (row["decision_step"], 7)):
                raise ValueError("action shape or executed block mismatch")
            for field in PHYSICAL:
                if handle[f"truth/{field}"].shape[0] != steps + 1:
                    raise ValueError(f"bad physical frame count: {field}")
            for field in ("success", "done", "returned_done"):
                if handle[f"truth/{field}"].shape != (steps,) or handle[f"truth/{field}"].dtype.kind != "b":
                    raise ValueError(f"missing/invalid boolean trace: {field}")
            for field in ("proprio", "object_pose", "finger_contacts", "sim_state", "primary_image", "wrist_image"):
                if handle[f"truth/t_plus_16/{field}"].shape != handle[f"truth/{field}"].shape[1:]:
                    raise ValueError(f"missing/invalid t+16 field: {field}")
            image_steps = sorted(set(range(17)) | set(range(16, steps + 1, 16)) | {steps})
            if (list(handle["truth/image_steps"][:]) != image_steps or
                    any(handle[f"truth/{field}"].shape[0] != len(image_steps) for field in ("primary_image", "wrist_image"))):
                raise ValueError("image retention policy mismatch")
            for field in ("proprio", "primary_image", "wrist_image", "actions"):
                if f"model_input/{field}" not in handle:
                    raise ValueError(f"missing model input: {field}")
    except (OSError, KeyError, TypeError, ValueError, IndexError) as error:
        raise ValueError(f"invalid offset cell {key}: {path}: {error}") from error


def inventory(chain, manifest, index, protocol_sha, *, digest=False):
    root = chain / "stage2" / manifest["run_dir"]
    if not root.is_dir():
        raise FileNotFoundError(root)
    paths, metadata, sidecars = {}, {}, set()
    for path in sorted(root.rglob("*")):
        if ".partial" in path.name:
            raise ValueError(f"partial offset file (state/slot/r in filename): {path}")
        if path.is_dir():
            continue
        if path.suffix == ".json":
            sidecars.add(path)
            continue
        if path.suffix != ".hdf5":
            raise ValueError(f"unexpected file in offset run tree: {path}")
        key, meta = offset_metadata(path)
        if key in paths:
            raise ValueError(f"duplicate offset tuple {key}: {paths[key]}, {path}")
        if key not in index or key[1] not in range(1, 7):
            raise ValueError(f"offset outside frozen prefix, slot or repetition {key}: {path}")
        paths[key], metadata[key] = path, meta
    if sidecars != {path.with_suffix(".json") for path in paths.values()}:
        raise ValueError(f"missing/orphan offset sidecars: {sorted(sidecars ^ {path.with_suffix('.json') for path in paths.values()})}")
    for key, path in paths.items():
        row = index[key]
        if path != chain / row["expected_path"]:
            raise ValueError(f"wrong offset path {key}: {path}; expected {row['expected_path']}")
        verify_offset(path, row, protocol_sha, metadata[key], digest=digest)
    return paths


def require_cells(expected, paths, index, *, exact=False):
    missing = expected - paths.keys()
    extra = paths.keys() - expected if exact else set()
    if missing or extra:
        raise ValueError(f"grid mismatch: missing={[(key, index[key]['expected_path']) for key in sorted(missing)]}; "
                         f"unexpected={[(key, str(paths[key])) for key in sorted(extra)]}")


def coverage(chain, manifest, index, paths, layers=("M",), *, allow_partial=False):
    expected = {key for key, row in index.items() if row["layer"] in layers and key[1]}
    if not allow_partial:
        require_cells(expected, paths, index, exact=True)
    report = {"offsets_expected": len(expected), "offsets_found": len(expected & paths.keys()),
              "native_reused": 0, "per_state": {}, "layers": {}, "partial_files": 0,
              "duplicate_keys": 0, "parse_errors": 0}
    for layer in layers:
        states = manifest["layers"][layer]
        for state in states:
            for rep in range(1, 9):
                verify_native(chain, index[state, 0, rep])
                report["native_reused"] += 1
            missing = [(state, slot, rep) for slot in range(1, 7) for rep in range(1, 9)
                       if (state, slot, rep) not in paths]
            report["per_state"][state] = {"complete": not missing,
                                         "missing": [{"cell": list(key), "path": index[key]["expected_path"]} for key in missing]}
        report["layers"][layer] = {"grid_states": sum(report["per_state"][state]["complete"] for state in states),
                                   "states_expected": len(states)}
    report["partial"] = report["offsets_found"] != report["offsets_expected"]
    report["final"] = not report["partial"] and not allow_partial
    report["coverage"] = ", ".join(f"{layer} {row['grid_states']}/{row['states_expected']}" for layer, row in report["layers"].items())
    return report


def temporary_output(chain, path):
    path = path.resolve()
    root = Path(tempfile.gettempdir()).resolve()
    if root not in path.parent.parents or chain in path.parents or not path.parent.is_dir():
        raise ValueError(f"--allow-partial requires an existing explicit subdirectory of {root} outside {chain}: {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chain", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--allow-partial", action="store_true")
    parser.add_argument("--with-fs", action="store_true")
    parser.add_argument("--recal", action="store_true")
    args = parser.parse_args()
    chain = args.chain.resolve()
    if args.allow_partial:
        temporary_output(chain, args.out)
    _, manifest, digest = frozen_inputs(chain, args.recal)
    index = manifest_rows(chain, manifest)
    paths = inventory(chain, manifest, index, digest, digest=True)
    result = coverage(chain, manifest, index, paths, ("M", "F", "S") if args.with_fs else ("M",), allow_partial=args.allow_partial)
    result["protocol_sha256"] = digest
    write_json(args.out, result)
    print(result["coverage"], "formal:", result["final"])


if __name__ == "__main__":
    main()
