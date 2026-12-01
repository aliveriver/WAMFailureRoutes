"""Build a tuple manifest from the authoritative native grid without writing to it."""
import argparse
import csv
import json
from pathlib import Path

import h5py
import numpy as np

from common import block_sha, cell, check_order, read_json, seed_for, sha, state_prefix, write_json
from offsets import AXES, MEASURED_M_PER_UNIT_STEP, build_offsets, kappa_for


def offset_blocks(block, kappas=None):
    if kappas is None:
        return build_offsets(block)
    return {0: block.copy(), **{slot: np.clip(block + np.r_[np.asarray(axis) *
            [kappas[key] for key in "xyz"], np.zeros(4)], -1.0, 1.0)
            for slot, (_, axis) in enumerate(AXES, 1)}}


def native_index(chain):
    layers = state_prefix(chain)
    states = set(sum(layers.values(), []))
    rows = {}
    path = chain / "stage0/candidates.json"
    for row in read_json(path):
        if row["state_id"] not in states:
            continue
        key = row["state_id"], row["slot"]
        if key in rows or type(key[1]) is not int or key[1] not in range(4):
            raise ValueError(f"duplicate or illegal native r=0 key {key}: {path}")
        rows[key] = row
    for layer, state_ids in layers.items():
        for state_id in state_ids:
            count = sum(rows[state_id, slot]["success"] for slot in range(4))
            if layer != ("F" if count == 0 else "S" if count == 4 else "M"):
                raise ValueError(f"native layer disagrees with r=0: {state_id}, {layer}, {path}")
    return layers, rows


def native_runs(chain, rows):
    scans = {}
    runs = chain / "stage1/runs"
    if not runs.is_dir():
        raise FileNotFoundError(runs)
    for path in sorted(runs.rglob("*")):
        if ".partial" in path.name:
            raise ValueError(f"partial native file: {path}")
        if path.suffix != ".hdf5":
            continue
        with h5py.File(path, "r") as handle:
            meta = json.loads(handle.attrs["metadata"])
        key = meta["state_id"], meta["candidate_slot"], meta["repetition"]
        state, slot, repetition = key
        if ((state, slot) not in rows or type(slot) is not int or type(repetition) is not int
                or repetition not in range(1, 9) or meta["candidate_id"] != rows[state, slot]["candidate_id"]
                or path.parent != runs / state / f"r{repetition}"
                or path.name != f"{meta['repeat_id']}.hdf5"):
            raise ValueError(f"illegal native key/identity {key}: {path}")
        if key in scans:
            raise ValueError(f"duplicate native key {key}: {scans[key][0]}, {path}")
        scans[key] = path, meta
    expected = {(state, slot, repetition) for state, slot in rows for repetition in range(1, 9)}
    if scans.keys() != expected:
        raise ValueError(f"native mismatch {sorted(expected ^ scans.keys())}: {runs}")
    return scans


def build_manifest(chain, *, kappas=None):
    stage2 = chain / "stage2"
    layers, rows = native_index(chain)
    runs = native_runs(chain, rows)
    calibration = read_json(stage2 / "action_to_metres.json")["empirical_per_step"]
    old = read_json(stage2 / "offsets_manifest.json")
    slopes = {axis: round(calibration[axis]["metres_per_action_unit"], 5) for axis in "xyz"}
    if slopes != MEASURED_M_PER_UNIT_STEP or slopes != old["measured_m_per_unit_step"]:
        raise ValueError("frozen action-to-metres slopes disagree")
    old_by_state = {row["state_id"]: row for row in old["entries"]}
    if len(old_by_state) != 70 or len(old["entries"]) != 70:
        raise ValueError("unexpected calibration manifest state grid")
    check_states = sorted(layers["M"], key=check_order)[:2]
    sample_states = [*check_states, next(state for state in layers["M"] if rows[state, 0]["decision_step"] > 0)]
    pick = {state: rep for state, rep in zip(sample_states, (1, 2, 8))}
    native_seed_checks = []
    entries = {layer: [] for layer in layers}
    run_dir = "runs" if kappas is None else "runs_kappa_recal"
    active_kappas = {axis: kappa_for(axis) for axis in "xyz"} if kappas is None else kappas
    flags = {}
    flags_path = chain / "stage0/events/events_r0.csv"
    with flags_path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            state = row["state_id"]
            if (state, 0) not in rows:
                continue
            value = {key: bool(int(row[key])) for key in ("start_contact", "start_lifted")}
            if state in flags and flags[state] != value:
                raise ValueError(f"inconsistent start flags for {state}: {flags_path}")
            flags[state] = value
    for layer, states in layers.items():
        for state in states:
            row = rows[state, 0]
            candidate = row["candidate_id"]
            raw = Path(row["raw"]["path"])
            source = chain / "stage1/inputs" / f"{candidate}.npz"
            if sha(raw) != row["raw"]["sha256"]:
                raise ValueError(f"native slot 0 r=0 SHA mismatch {state}: {raw}")
            with np.load(source, allow_pickle=False) as handle, h5py.File(raw, "r") as original:
                block = handle["executed_actions"]
                raw_block = original["actions/executed_actions"][:]
                if (block.shape != (16, 7) or not np.isfinite(block).all() or np.max(abs(block)) > 1
                        or block_sha(block) != block_sha(raw_block)
                        or block_sha(block) != block_sha(original["actions/full_executed"][:16])):
                    raise ValueError(f"invalid native slot 0 r=0 block {state}: {source}, {raw}")
            blocks = offset_blocks(block, kappas)
            group, decision = row["source_group"], row["decision_step"]
            if old_by_state[state]["native_candidate_id"] != candidate:
                raise ValueError(f"calibration manifest/native mismatch {state}: {raw}")
            for slot, action_block in blocks.items():
                if not np.array_equal(action_block[:, 3:], block[:, 3:]):
                    raise ValueError(f"rotation/gripper changed {state}, {slot}: {source}")
                if slot:
                    axis_name, unit = AXES[slot - 1]
                    axis = (slot - 1) // 2
                    predicted = float((action_block[:, :3] - block[:, :3]).sum(axis=0) @ np.asarray(unit)
                                      * slopes[axis_name[0]])
                    if kappas is None:
                        previous = old_by_state[state]["slots"][slot]["max_abs_delta"]
                        if not np.isclose(np.abs(action_block - block).max(), previous, rtol=0, atol=1e-12):
                            raise ValueError(f"legacy predicted block mismatch {state}, {slot}: {source}")
                else:
                    predicted = 0.0
                for repetition in range(1, 9):
                    key = (state, slot, repetition)
                    source_path, native_meta = runs[state, 0, repetition]
                    first_seed = seed_for(group, decision, decision + 16, repetition)
                    if slot == 0:
                        with h5py.File(source_path, "r") as native:
                            reused_block = native["actions/executed_actions"][:]
                        if block_sha(block) != block_sha(reused_block):
                            raise ValueError(f"native action block mismatch {key}: {source_path}")
                        if (native_meta["seed"] != first_seed or native_meta["continuation"][0]
                                != {"absolute_step": decision + 16, "seed": first_seed}):
                            raise ValueError(f"native seed mismatch {key}: {source_path}")
                        if pick.get(state) == repetition:
                            native_seed_checks.append({"cell": list(key), "path": str(source_path),
                                                       "stored": native_meta["seed"], "recomputed": first_seed,
                                                       "first_absolute_step": decision + 16})
                        destination = source_path.relative_to(chain).as_posix()
                    else:
                        destination = f"stage2/{run_dir}/{state}/r{repetition}/{candidate}_off{slot}_rep{repetition}.hdf5"
                    entries[layer].append({"state_id": state, "offset_slot": slot, "repetition": repetition,
                                           "layer": layer, "source_group": group, "decision_step": decision,
                                           "task": row["task"], "partition": row["partition"], "seed": first_seed,
                                           "candidate_id": candidate, "source_hdf5": str(raw),
                                           "source_hdf5_sha256": row["raw"]["sha256"],
                                           "source_npz": source.relative_to(chain).as_posix(),
                                           "source_block_sha256": block_sha(block), "block_sha256": block_sha(action_block),
                                           "signed_linear_prediction_m": predicted, "expected_path": destination,
                                           "native_slot0_reference": source_path.relative_to(chain).as_posix()})
    if [len(entries[layer]) for layer in layers] != [1680, 448, 1792] or len(native_seed_checks) != 3:
        raise ValueError("unexpected manifest cardinality or seed audit")
    return {"schema_version": 2, "status": "frozen_plan_not_run_inventory", "candidate_count": 7,
            "layers": layers, "entries": entries["M"], "extension_entries": entries["F"] + entries["S"],
            "check_states": [{"state_id": state, "sha256": check_order(state)} for state in check_states],
            "native_seed_spot_checks": native_seed_checks, "native_slot0_seeds_verified": 560,
            "kappa_per_axis": active_kappas, "first_continuation_query": "decision_step + 16",
            "r0_start_flags": flags, "run_dir": run_dir, "calibration_slopes": slopes,
            "legacy_unclipped_displacement_m": old["predicted_displacement_m"],
            "linear_prediction_definition": "signed sum of clipped deltas times calibrated slope; not a measurement"}


def initial_gap(chain, manifest):
    root = chain / "stage2" / manifest["run_dir"]
    if not root.is_dir():
        raise FileNotFoundError(root)
    existing = [str(path) for path in root.rglob("*") if path.is_file()]
    if existing:
        raise ValueError(f"Stage A requires empty active offset tree: {existing[:5]}")
    return {"kind": "pre-GPU inventory, not an analysis", "final": False, "native_M_reused_exists": 240,
            "missing_M_offsets": [{"cell": list(cell(row)), "path": row["expected_path"]}
                                  for row in manifest["entries"] if row["offset_slot"]],
            "new_expected_M": 1440, "new_expected_optional_FS": 1920, "partial": 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chain", required=True, type=Path)
    args = parser.parse_args()
    chain = args.chain.resolve()
    manifest = build_manifest(chain)
    gap = initial_gap(chain, manifest)
    write_json(chain / "stage2/offset_manifest.json", manifest)
    write_json(chain / "stage2/gap_pre_gpu.json", gap)
    print("M missing 1440; 240 native M slot-0 reuse files; seed audit 3/3 and all 560 checked")


if __name__ == "__main__":
    main()
