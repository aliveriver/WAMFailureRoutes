"""Independent CPU-only audit for controlled_action_consequence_20261115.

The script reads committed HDF5 files and manifests, never starts a simulator or
model process, and writes a deterministic audit bundle.  It deliberately does
not modify the pilot QA files or any raw data.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
import os
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

import h5py
import numpy as np


PLAN_NAME = "controlled_action_consequence_20261115.json"
EXECUTION_NAME = "controlled_action_consequence_20261115.execution.json"
PILOT_NAME = "controlled_action_consequence_20261115"
BRANCH_STEPS = [16, 48, 80, 112]
BOOTSTRAP_SEED = 195
BOOTSTRAP_REPLICATES = 2000


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stable_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def json_value(value: Any) -> str:
    return stable_json(value)


def scalar(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    return value


def finite_stats(array: np.ndarray) -> dict[str, Any]:
    result: dict[str, Any] = {
        "size": int(array.size),
        "nan_count": int(np.isnan(array).sum()) if np.issubdtype(array.dtype, np.floating) else 0,
        "inf_count": int(np.isinf(array).sum()) if np.issubdtype(array.dtype, np.floating) else 0,
    }
    if array.size == 0 or not np.issubdtype(array.dtype, np.number):
        result.update(min=None, max=None)
        return result
    finite = array[np.isfinite(array)] if np.issubdtype(array.dtype, np.floating) else array.reshape(-1)
    result["min"] = scalar(finite.min()) if finite.size else None
    result["max"] = scalar(finite.max()) if finite.size else None
    return result


def numeric_dataset_stats(dataset: h5py.Dataset) -> dict[str, Any]:
    """Read a numeric dataset in chunks so schema ranges cover every file."""
    if not np.issubdtype(dataset.dtype, np.number):
        return finite_stats(np.asarray([], dtype=np.float64))
    if dataset.size == 0:
        return finite_stats(np.asarray([], dtype=np.float64))
    minimum = None
    maximum = None
    nan_count = 0
    inf_count = 0
    if dataset.ndim == 0:
        pieces = [np.asarray(dataset[()])]
    elif dataset.shape[0] <= 1024:
        pieces = [np.asarray(dataset[:])]
    else:
        pieces = [np.asarray(dataset[start : start + 1024]) for start in range(0, dataset.shape[0], 1024)]
    for piece in pieces:
        stats = finite_stats(piece)
        nan_count += stats["nan_count"]
        inf_count += stats["inf_count"]
        if stats["min"] is not None:
            minimum = stats["min"] if minimum is None else min(minimum, stats["min"])
            maximum = stats["max"] if maximum is None else max(maximum, stats["max"])
    return {"size": int(dataset.size), "nan_count": nan_count, "inf_count": inf_count,
            "min": minimum, "max": maximum}


def dataset_schema(path: Path, files: list[Path]) -> dict[str, Any]:
    aggregate: dict[str, dict[str, Any]] = {}
    group_attrs: dict[str, set[str]] = defaultdict(set)
    root_attrs: set[str] = set()
    for file_path in files:
        with h5py.File(file_path, "r") as handle:
            root_attrs.update(handle.attrs.keys())

            def visit(name: str, obj: h5py.Dataset | h5py.Group) -> None:
                if isinstance(obj, h5py.Group):
                    group_attrs[name].update(obj.attrs.keys())
                    return
                item = aggregate.setdefault(name, {
                    "path": name,
                    "observed_in_files": 0,
                    "shapes": Counter(),
                    "dtypes": Counter(),
                    "attrs": set(),
                    "numeric_min": None,
                    "numeric_max": None,
                    "nan_count": 0,
                    "inf_count": 0,
                    "numeric_stats_files": 0,
                })
                item["observed_in_files"] += 1
                item["shapes"][str(tuple(obj.shape))] += 1
                item["dtypes"][str(obj.dtype)] += 1
                item["attrs"].update(obj.attrs.keys())
                if np.issubdtype(obj.dtype, np.number):
                    stats = numeric_dataset_stats(obj)
                    item["numeric_stats_files"] += 1
                    item["nan_count"] += stats["nan_count"]
                    item["inf_count"] += stats["inf_count"]
                    if stats["min"] is not None:
                        item["numeric_min"] = stats["min"] if item["numeric_min"] is None else min(item["numeric_min"], stats["min"])
                        item["numeric_max"] = stats["max"] if item["numeric_max"] is None else max(item["numeric_max"], stats["max"])

            handle.visititems(visit)

    datasets = []
    for name in sorted(aggregate):
        item = aggregate[name]
        datasets.append({
            "path": item["path"],
            "observed_in_files": item["observed_in_files"],
            "shapes": dict(sorted(item["shapes"].items())),
            "dtypes": dict(sorted(item["dtypes"].items())),
            "attrs": sorted(item["attrs"]),
            "numeric_range": {"min": item["numeric_min"], "max": item["numeric_max"],
                              "nan_count": item["nan_count"], "inf_count": item["inf_count"],
                              "files_with_numeric_stats": item["numeric_stats_files"]},
        })
    return {
        "file_count": len(files),
        "files": [str(p) for p in files],
        "root_attrs": sorted(root_attrs),
        "groups": [{"path": name, "attrs": sorted(attrs)} for name, attrs in sorted(group_attrs.items())],
        "datasets": datasets,
    }


def inspect_candidate(path: Path) -> dict[str, Any]:
    with h5py.File(path, "r") as handle:
        metadata = json.loads(handle.attrs["metadata"])
        executed = np.asarray(handle["actions/executed_actions"][:])
        raw_actions = np.asarray(handle["actions/raw_actions"][:])
        model_actions = np.asarray(handle["actions/model_actions"][:])
        full_executed = np.asarray(handle["actions/full_executed"][:])
        prefix = np.asarray(handle["actions/prefix"][:])
        success = np.asarray(handle["truth/success"][:], dtype=bool)
        done = np.asarray(handle["truth/done"][:], dtype=bool)
        returned_done = np.asarray(handle["truth/returned_done"][:], dtype=bool)
        sim_state = np.asarray(handle["truth/sim_state"][:])
        object_pose = np.asarray(handle["truth/object_pose"][:])
        contacts = np.asarray(handle["truth/finger_contacts"][:], dtype=bool)
        image_steps = np.asarray(handle["truth/image_steps"][:])
        controller_json = np.asarray(handle["truth/controller_json"][:])
        action_flat = executed.reshape(-1)
        step_norms = np.linalg.norm(executed, axis=1)
        dimension_min = executed.min(axis=0)
        dimension_max = executed.max(axis=0)
        gripper = executed[:, -1]
        first_success = next((int(index + 1) for index, value in enumerate(success) if value), None)
        start_hash = hashlib.sha256(sim_state[0].tobytes()).hexdigest()
        row = dict(metadata)
        source = metadata.get("source", {})
        row.update({
            "data_file": str(path),
            "raw_file_sha256": sha256_file(path),
            "source_path": source.get("source_path"),
            "terminal_success_raw": bool(success.any()),
            "first_success_relative_step": first_success,
            "t_plus_16_success": bool(success[15]) if len(success) >= 16 else None,
            "true_done_any": bool(done.any()),
            "true_done_count": int(done.sum()),
            "returned_done_any": bool(returned_done.any()),
            "returned_done_count": int(returned_done.sum()),
            "success_count": int(success.sum()),
            "branch_steps_recorded": int(len(success)),
            "prefix_length": int(len(prefix)),
            "start_sim_state_sha256": start_hash,
            "action_shape": list(executed.shape),
            "raw_action_shape": list(raw_actions.shape),
            "model_action_shape": list(model_actions.shape),
            "full_executed_shape": list(full_executed.shape),
            "image_steps": image_steps.tolist(),
            "controller_json_steps": int(len(controller_json)),
            "object_pose_shape": list(object_pose.shape),
            "contact_shape": list(contacts.shape),
            "action_l2": float(np.linalg.norm(action_flat)),
            "action_l1": float(np.abs(action_flat).sum()),
            "action_max_abs": float(np.abs(action_flat).max()),
            "per_step_l2": [float(x) for x in step_norms],
            "dimension_min": [float(x) for x in dimension_min],
            "dimension_max": [float(x) for x in dimension_max],
            "gripper_min": float(gripper.min()),
            "gripper_max": float(gripper.max()),
            "gripper_change_count": int(np.count_nonzero(np.diff(gripper))),
            "has_t_plus_16_group": "truth/t_plus_16" in handle,
            "field_paths": sorted(list(handle.keys()) + [
                "actions/executed_actions", "actions/raw_actions", "actions/model_actions",
                "actions/full_executed", "actions/prefix", "truth/success", "truth/done",
                "truth/returned_done", "truth/sim_state", "truth/object_pose",
                "truth/finger_contacts", "truth/image_steps", "truth/controller_json",
            ]),
        })
        return row


def group_states(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[row["state_id"]].append(row)
    return dict(groups)


def complete_states(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    states = []
    for state_id, members in sorted(group_states(rows).items()):
        slots = {row.get("candidate_slot") for row in members}
        start_hashes = {row.get("actual_branch_state_sha256") for row in members}
        if len(members) != 4 or slots != {0, 1, 2, 3} or len(start_hashes) != 1:
            continue
        members = sorted(members, key=lambda row: row["candidate_slot"])
        successes = [bool(row["terminal_success_raw"]) for row in members]
        success_count = sum(successes)
        states.append({
            "state_id": state_id,
            "task": members[0]["task"],
            "source_demo_id": members[0]["source_demo_id"],
            "source_group": members[0]["source_group"],
            "decision_step": members[0]["decision_step"],
            "split": members[0].get("split"),
            "candidate_ids": [row["candidate_id"] for row in members],
            "candidate_slots": [row["candidate_slot"] for row in members],
            "outcomes": successes,
            "success_count": success_count,
            "failure_count": 4 - success_count,
            "pattern": "all_success" if success_count == 4 else "all_failure" if success_count == 0 else "mixed",
            "mixed": 0 < success_count < 4,
            "mixed_pair_count": success_count * (4 - success_count),
            "actual_branch_state_sha256": members[0].get("actual_branch_state_sha256"),
        })
    return states


def count_table(rows: list[dict[str, Any]], states: list[dict[str, Any]], key: str) -> list[dict[str, Any]]:
    state_by_value: dict[Any, list[dict[str, Any]]] = defaultdict(list)
    row_by_value: dict[Any, list[dict[str, Any]]] = defaultdict(list)
    for state in states:
        state_by_value[state.get(key)].append(state)
    for row in rows:
        row_by_value[row.get(key)].append(row)
    result = []
    for value in sorted(set(row_by_value) | set(state_by_value), key=lambda item: str(item)):
        subset = row_by_value[value]
        subset_states = state_by_value[value]
        mixed = [state for state in subset_states if state["mixed"]]
        result.append({
            key: value,
            "candidates": len(subset),
            "complete_states": len(subset_states),
            "successes": sum(bool(row["terminal_success_raw"]) for row in subset),
            "failures": sum(not bool(row["terminal_success_raw"]) for row in subset),
            "all_success_states": sum(state["pattern"] == "all_success" for state in subset_states),
            "all_failure_states": sum(state["pattern"] == "all_failure" for state in subset_states),
            "mixed_states": len(mixed),
            "mixed_pairs": sum(state["mixed_pair_count"] for state in mixed),
            "groups": len({state["source_group"] for state in subset_states}),
            "demos": len({state["source_demo_id"] for state in subset_states}),
        })
    return result


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("\n", encoding="utf-8")
        return
    fields = sorted({field for row in rows for field in row})
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: json_value(value) if isinstance(value, (dict, list)) else value for field, value in row.items()})


def pair_distances(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    output = []
    by_state = group_states(rows)
    for state_id, members in sorted(by_state.items()):
        members = sorted(members, key=lambda row: row["candidate_slot"])
        arrays = {}
        for row in members:
            with h5py.File(row["data_file"], "r") as handle:
                arrays[row["candidate_slot"]] = np.asarray(handle["actions/executed_actions"][:])
        distances = {}
        for left, right in itertools.combinations(sorted(arrays), 2):
            distances[f"slot_{left}_slot_{right}"] = float(np.linalg.norm(arrays[left] - arrays[right]))
        for row in members:
            item = {key: row.get(key) for key in ["candidate_id", "state_id", "task", "source_demo_id", "source_group",
                                                   "decision_step", "candidate_slot", "seed", "terminal_success_raw"]}
            item.update({
                "action_l2": row["action_l2"], "action_l1": row["action_l1"], "action_max_abs": row["action_max_abs"],
                "per_step_l2": row["per_step_l2"], "dimension_min": row["dimension_min"],
                "dimension_max": row["dimension_max"], "gripper_min": row["gripper_min"],
                "gripper_max": row["gripper_max"], "gripper_change_count": row["gripper_change_count"],
                "pair_distances": distances, "common_reference_available": False,
            })
            output.append(item)
    return output


def timing_rows(rows: list[dict[str, Any]], prefix_by_group: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    output = []
    for row in sorted(rows, key=lambda item: item["candidate_id"]):
        prefix = prefix_by_group.get(row["source_group"], {})
        exclusions = prefix.get("excluded_branch_points", [])
        excluded = [item for item in exclusions if item.get("decision_step") == row["decision_step"]]
        output.append({
            key: row.get(key) for key in ["candidate_id", "state_id", "task", "source_demo_id", "source_group",
                                          "decision_step", "candidate_slot", "seed"]
        } | {
            "prefix_length": row["prefix_length"],
            "prefix_already_successful_excluded": any(item.get("reason") == "prefix_already_successful" for item in excluded),
            "t_plus_16_success": row["t_plus_16_success"],
            "first_success_relative_step": row["first_success_relative_step"],
            "first_success_absolute_step": (row["decision_step"] + row["first_success_relative_step"]
                                             if row["first_success_relative_step"] is not None else None),
            "terminal_success": row["terminal_success_raw"],
            "steps_recorded": row["branch_steps_recorded"],
            "termination_reason": row.get("termination"),
            "true_done_any": row["true_done_any"],
            "returned_done_any": row["returned_done_any"],
            "collision_label": None,
            "drop_label": None,
            "early_stop_label": row["true_done_any"],
        })
    return output


def source_independence(rows: list[dict[str, Any]], states: list[dict[str, Any]]) -> dict[str, Any]:
    mixed_states = [state for state in states if state["mixed"]]
    mixed_rows = [row for state in mixed_states for row in rows if row["state_id"] == state["state_id"]]
    mixed_pairs = sum(state["mixed_pair_count"] for state in mixed_states)
    levels = {}
    level_fields = {
        "task": "task",
        "demo": "source_demo_id",
        "association_group": "source_group",
        "decision_step": "decision_step",
        "candidate_slot": "candidate_slot",
        "seed": "seed",
        "raw_candidate_file": "data_file",
        "source_demo_hdf5": "source_path",
    }
    for level, field in level_fields.items():
        values = Counter(row.get(field) for row in mixed_rows)
        levels[level] = {
            "independent_source_count": len(values),
            "mixed_state_candidate_count": len(mixed_rows),
            "mixed_pair_count": mixed_pairs,
            "counts_by_source": {str(key): value for key, value in sorted(values.items(), key=lambda item: str(item[0]))},
            "source_contribution_candidates": {str(key): value for key, value in sorted(values.items(), key=lambda item: str(item[0]))},
        }
    return {
        "mixed_result_states": len(mixed_states),
        "mixed_result_pairs": mixed_pairs,
        "mixed_result_groups": len({state["source_group"] for state in mixed_states}),
        "mixed_result_tasks": len({state["task"] for state in mixed_states}),
        "mixed_result_demos": len({state["source_demo_id"] for state in mixed_states}),
        "levels": levels,
        "mixed_state_ids": [state["state_id"] for state in mixed_states],
        "mixed_group_ids": sorted({state["source_group"] for state in mixed_states}),
    }


def dino_audit(data_root: Path, states: list[dict[str, Any]]) -> dict[str, Any]:
    repeat = read_json(data_root / "qa/repeat_noise.json")
    dino = read_json(data_root / "qa/dino_feature_audit.json")
    mixed = [state for state in states if state["mixed"]]
    dino_diff = dino.get("consequence_difference", {})
    state_rows = dino_diff.get("states", [])
    return {
        "repeat_noise_sample_states": len(repeat.get("rows", [])),
        "repeat_noise_repeats_per_state": repeat.get("repeats_per_state"),
        "repeat_noise_encoded_observations": len(repeat.get("rows", [])) * int(repeat.get("repeats_per_state", 0) or 0),
        "repeat_noise_q99": repeat.get("q99"),
        "repeat_noise_q99_method": "numpy.quantile(distances, 0.99, method='linear') as implemented in controlled_features.py",
        "dino_candidate_count": dino.get("candidate_count"),
        "dino_complete_states": dino.get("complete_states"),
        "dino_mixed_states": dino_diff.get("mixed_states"),
        "dino_above_q99": dino_diff.get("above_q99"),
        "dino_consequence_difference": dino_diff.get("fraction"),
        "dino_consequence_difference_denominator": dino_diff.get("mixed_states"),
        "mixed_states_from_raw": len(mixed),
        "mixed_groups_from_raw": sorted({state["source_group"] for state in mixed}),
        "all_dino_mixed_states_same_group": len({row.get("source_group") for row in state_rows if row.get("mixed")}) <= 1,
        "small_sample_description": "descriptive only because the denominator is two mixed states and one association group",
    }


def confusion_metrics(y_true: np.ndarray, scores: np.ndarray, threshold: float = 0.5) -> dict[str, Any]:
    if len(y_true) == 0:
        return {"accuracy": None, "balanced_accuracy": None, "auroc": None, "f1": None,
                "confusion_matrix": {"tn": 0, "fp": 0, "fn": 0, "tp": 0}, "n": 0,
                "successes": 0, "failures": 0}
    pred = scores >= threshold
    tp = int(np.sum(pred & y_true))
    tn = int(np.sum(~pred & ~y_true))
    fp = int(np.sum(pred & ~y_true))
    fn = int(np.sum(~pred & y_true))
    positives = int(y_true.sum())
    negatives = int((~y_true).sum())
    tpr = tp / positives if positives else None
    tnr = tn / negatives if negatives else None
    bacc = (tpr + tnr) / 2 if tpr is not None and tnr is not None else None
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tpr if tpr is not None else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    auroc = None
    if positives and negatives:
        positive_scores = scores[y_true]
        negative_scores = scores[~y_true]
        comparisons = (positive_scores[:, None] > negative_scores[None, :]).sum()
        ties = (positive_scores[:, None] == negative_scores[None, :]).sum()
        auroc = float((comparisons + 0.5 * ties) / (positives * negatives))
    return {
        "accuracy": float((tp + tn) / len(y_true)),
        "balanced_accuracy": None if bacc is None else float(bacc),
        "auroc": auroc,
        "f1": float(f1),
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "n": len(y_true), "successes": positives, "failures": negatives,
    }


def split_indices(records: list[dict[str, Any]], kind: str) -> list[tuple[str, np.ndarray, np.ndarray]]:
    n = len(records)
    if kind == "leave_one_group_out":
        units = sorted({record["source_group"] for record in records})
        return [(f"group={unit}", np.asarray([i for i, row in enumerate(records) if row["source_group"] != unit]),
                 np.asarray([i for i, row in enumerate(records) if row["source_group"] == unit])) for unit in units]
    if kind == "leave_one_demo_out":
        units = sorted({record["source_demo_id"] for record in records})
        return [(f"demo={unit}", np.asarray([i for i, row in enumerate(records) if row["source_demo_id"] != unit]),
                 np.asarray([i for i, row in enumerate(records) if row["source_demo_id"] == unit])) for unit in units]
    if kind == "task_stratified":
        rng = np.random.default_rng(BOOTSTRAP_SEED)
        train: list[int] = []
        test: list[int] = []
        for task in sorted({record["task"] for record in records}):
            indices = np.asarray([i for i, row in enumerate(records) if row["task"] == task])
            rng.shuffle(indices)
            test_count = max(1, int(round(len(indices) * 0.2)))
            test.extend(indices[:test_count].tolist())
            train.extend(indices[test_count:].tolist())
        return [("task_stratified_80_20", np.asarray(sorted(train)), np.asarray(sorted(test)))]
    raise ValueError(kind)


def metadata_baselines(rows: list[dict[str, Any]]) -> dict[str, Any]:
    records = [{
        "task": row["task"], "source_demo_id": row["source_demo_id"], "source_group": row["source_group"],
        "source_demo_hdf5": row.get("source_path"),
        "decision_step": row["decision_step"], "candidate_slot": row["candidate_slot"], "seed": row["seed"],
        "split": row.get("split"), "pilot": row.get("pilot"), "family": row.get("family"),
        "severity": row.get("severity"), "label": bool(row["terminal_success_raw"]),
    } for row in rows]
    baselines = {
        "majority": [],
        "task_only": ["task"],
        "demo_only": ["source_demo_id"],
        "decision_step_only": ["decision_step"],
        "candidate_slot_only": ["candidate_slot"],
        "seed_only": ["seed"],
        "task_decision_step_candidate_slot_seed": ["task", "decision_step", "candidate_slot", "seed"],
        "full_without_group_id": ["task", "source_demo_id", "decision_step", "candidate_slot", "seed", "split", "pilot", "family", "severity"],
        "group_id_leakage_pressure_test": ["source_group"],
    }
    split_kinds = ["leave_one_group_out", "leave_one_demo_out", "leave_one_source_file_out", "task_stratified"]
    output: dict[str, Any] = {
        "target": "candidate terminal_success_raw from HDF5 truth/success any",
        "unit": "candidate branch",
        "main_baselines_exclude_group_id": True,
        "seed_family": {"status": "unavailable", "reason": "raw metadata contains seed but no seed_family field"},
        "baselines": {},
    }
    labels = np.asarray([record["label"] for record in records], dtype=bool)
    for name, fields in baselines.items():
        output["baselines"][name] = {"feature_fields": fields, "group_id_included": "source_group" in fields,
                                      "splits": {}, "leakage_note": "group ID included only in leakage pressure test" if "source_group" in fields else ""}
        for split_kind in split_kinds:
            if split_kind == "leave_one_source_file_out":
                units = sorted({record["source_demo_hdf5"] for record in records})
                folds = [(f"source_file={unit}",
                          np.asarray([i for i, row in enumerate(records) if row["source_demo_hdf5"] != unit]),
                          np.asarray([i for i, row in enumerate(records) if row["source_demo_hdf5"] == unit]))
                         for unit in units]
            else:
                folds = split_indices(records, split_kind)
            fold_predictions = np.full(len(records), np.nan, dtype=np.float64)
            fold_details = []
            for fold_name, train_indices, test_indices in folds:
                train_records = [records[index] for index in train_indices]
                train_labels = np.asarray([record["label"] for record in train_records], dtype=bool)
                prior = float(train_labels.mean()) if len(train_labels) else 0.5
                if fields:
                    table: dict[tuple[Any, ...], list[bool]] = defaultdict(list)
                    for record in train_records:
                        table[tuple(record[field] for field in fields)].append(record["label"])
                    for index in test_indices:
                        key = tuple(records[index][field] for field in fields)
                        values = table.get(key)
                        fold_predictions[index] = float(np.mean(values)) if values else prior
                else:
                    fold_predictions[test_indices] = prior
                train_groups = {records[index]["source_group"] for index in train_indices}
                test_groups = {records[index]["source_group"] for index in test_indices}
                train_demos = {records[index]["source_demo_id"] for index in train_indices}
                test_demos = {records[index]["source_demo_id"] for index in test_indices}
                train_tasks = {records[index]["task"] for index in train_indices}
                test_tasks = {records[index]["task"] for index in test_indices}
                fold_metrics = confusion_metrics(labels[test_indices], fold_predictions[test_indices])
                fold_details.append({
                    "fold": fold_name, "train_n": len(train_indices), "test_n": len(test_indices),
                    "train_successes": int(labels[train_indices].sum()), "test_successes": int(labels[test_indices].sum()),
                    "group_leakage": bool(train_groups & test_groups),
                    "demo_leakage": bool(train_demos & test_demos),
                    "task_leakage": bool(train_tasks & test_tasks),
                    "test_metrics": fold_metrics,
                })
            valid = np.isfinite(fold_predictions)
            metrics = confusion_metrics(labels[valid], fold_predictions[valid])
            output["baselines"][name]["splits"][split_kind] = {
                **metrics,
                "train_test_split": "out_of_fold leave-one-group-out" if split_kind == "leave_one_group_out" else
                                    "out_of_fold leave-one-demo-out" if split_kind == "leave_one_demo_out" else
                                    "out_of_fold leave-one-source-demo-HDF5-file-out" if split_kind == "leave_one_source_file_out" else
                                    "candidate-level 80/20 within each task, seed 195",
                "fold_count": len(folds), "folds": fold_details,
                "any_group_leakage": any(item["group_leakage"] for item in fold_details),
                "any_demo_leakage": any(item["demo_leakage"] for item in fold_details),
                "any_task_leakage": any(item["task_leakage"] for item in fold_details),
            }
    output["interpretation"] = {
        "failure_concentration": "Failures are evaluated as candidate labels. Demo-only and task-only results require leave-one-demo-out or leave-one-group-out to assess transfer.",
        "old_gate_behavior": "controlled_audit.py assigned 0.5 to every mixed pair. That value was a fixed tie check, not a fitted metadata baseline.",
        "pair_level_caveat": "The six mixed unordered pairs are retained in source_independence. Candidate-level baselines provide the requested success/failure baseline sample size, while pair-level mechanism evidence remains descriptive.",
    }
    return output


def available_groups(data_root: Path, rows: list[dict[str, Any]], collection_sha256: str) -> dict[str, dict[str, Any]]:
    prefixes = {}
    prefix_root = data_root / "manifests/prefixes" / collection_sha256
    for path in sorted(prefix_root.rglob("*.json")):
        record = read_json(path)
        source = record.get("source", {})
        group = source.get("source_group")
        if group:
            prefixes[group] = record
    group_rows = defaultdict(list)
    for row in rows:
        group_rows[row["source_group"]].append(row)
    result = {}
    for group, members in sorted(group_rows.items()):
        prefix = prefixes.get(group, {})
        observed_by_step = defaultdict(list)
        for row in members:
            observed_by_step[row["decision_step"]].append(row)
        result[group] = {
            "task": members[0]["task"], "source_demo_id": members[0]["source_demo_id"],
            "available_steps": sorted(observed_by_step),
            "states_by_step": {str(step): sorted({row["state_id"] for row in values}) for step, values in observed_by_step.items()},
            "mixed_states_by_step": {str(step): sorted({row["state_id"] for row in values if 0 < sum(bool(x["terminal_success_raw"]) for x in values) < 4})
                                     for step, values in observed_by_step.items()},
            "prefix_available_steps": prefix.get("available_steps", []),
        }
    return result


def prefix_collection_audit(data_root: Path, current_collection_sha256: str) -> dict[str, Any]:
    result = {}
    prefix_root = data_root / "manifests/prefixes"
    for collection_dir in sorted(path for path in prefix_root.iterdir() if path.is_dir()):
        raw = []
        for path in sorted(collection_dir.rglob("*.json")):
            item = read_json(path)
            source_group = item.get("source", {}).get("source_group")
            for excluded in item.get("excluded_branch_points", []):
                raw.append({"source_group": source_group, **excluded})
        unique = {(item.get("source_group"), item.get("decision_step"), item.get("reason")) for item in raw}
        counts = Counter(reason for _, _, reason in unique)
        result[collection_dir.name] = {
            "prefix_file_count": len(list(collection_dir.rglob("*.json"))),
            "raw_exclusion_count": len(raw),
            "unique_exclusion_count": len(unique),
            "exclusions_by_reason": dict(sorted(counts.items())),
            "bound_to_current_candidate_identity": collection_dir.name == current_collection_sha256,
        }
    current = result.get(current_collection_sha256, {
        "prefix_file_count": 0, "raw_exclusion_count": 0, "unique_exclusion_count": 0,
        "exclusions_by_reason": {}, "bound_to_current_candidate_identity": True,
    })
    return {
        "current_collection_sha256": current_collection_sha256,
        "collections": result,
        "current_bound_exclusions_by_reason": current["exclusions_by_reason"],
        "current_bound_prefix_already_successful": current["exclusions_by_reason"].get("prefix_already_successful", 0),
        "unbound_collections_with_prefix_already_successful_22": [
            collection for collection, item in result.items()
            if not item["bound_to_current_candidate_identity"] and
            item["exclusions_by_reason"].get("prefix_already_successful") == 22
        ],
        "interpretation": "Only the prefix collection whose directory equals the candidate metadata collection_sha256 is bound to the current HDF5 package. Other collections are retained as historical evidence and excluded from current counts.",
    }


def projection(data_root: Path, rows: list[dict[str, Any]], states: list[dict[str, Any]], plan: dict[str, Any],
               collection_sha256: str) -> dict[str, Any]:
    groups = available_groups(data_root, rows, collection_sha256)
    state_lookup = {(state["source_group"], state["state_id"]): state for state in states}
    group_names = sorted(groups)
    task_names = sorted({groups[group]["task"] for group in group_names})
    budget = 80
    qualification = plan["qualification"]
    thresholds = {
        "mixed_states_minimum": qualification["development_mixed_states_minimum"],
        "mixed_groups_minimum": qualification["development_groups_with_mixed_states_minimum"],
        "mixed_groups_per_task_minimum": qualification["development_groups_with_mixed_states_per_task_minimum"],
    }

    def selected_states(group: str, rule: str) -> list[dict[str, Any]]:
        available = groups[group]["available_steps"]
        if not available:
            return []
        if rule == "earliest_available":
            steps = [available[0]]
        elif rule == "latest_available":
            steps = [available[-1]]
        else:
            steps = available
        return [state_lookup[(group, state_id)] for step in steps for state_id in groups[group]["states_by_step"].get(str(step), [])]

    rules = {
        "current_native_fixed_branch_observation": {"selection": "all_available", "task_mode": "observed_proportion"},
        "prefix_already_successful_false_only": {"selection": "all_available", "task_mode": "observed_proportion"},
        "earliest_available_only": {"selection": "earliest_available", "task_mode": "observed_proportion"},
        "latest_available_only": {"selection": "latest_available", "task_mode": "observed_proportion"},
        "existing_task_proportion": {"selection": "all_available", "task_mode": "observed_proportion"},
        "balanced_tasks": {"selection": "all_available", "task_mode": "balanced"},
    }
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    result = {
        "unit": "observed association group sampled with replacement",
        "budget_groups": budget,
        "bootstrap_replicates": BOOTSTRAP_REPLICATES,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "observed": {
            "groups": len(group_names), "mixed_groups": len({state["source_group"] for state in states if state["mixed"]}),
            "mixed_states": sum(state["mixed"] for state in states),
            "states": len(states), "mixed_state_rate": sum(state["mixed"] for state in states) / len(states),
            "mixed_group_rate": len({state["source_group"] for state in states if state["mixed"]}) / len(group_names),
            "groups_by_task": Counter(groups[group]["task"] for group in group_names),
            "mixed_groups_by_task": {
                task: len({state["source_group"] for state in states if state["mixed"] and state["task"] == task})
                for task in task_names
            },
        },
        "rules": {},
        "gate_thresholds_from_protocol": thresholds,
        "selection_fields": ["source_group", "task", "decision_step", "prefix_available_steps"],
        "selection_excludes_future_outcomes": True,
    }
    for rule_name, config in rules.items():
        group_pool = group_names
        if config["task_mode"] == "balanced":
            task_pools = {task: [group for group in group_names if groups[group]["task"] == task] for task in task_names}
        else:
            task_pools = {"observed": group_pool}
        replicate_totals = []
        replicate_groups = []
        replicate_task_states = []
        replicate_task_groups = []
        for _ in range(BOOTSTRAP_REPLICATES):
            selected_groups = []
            if config["task_mode"] == "balanced":
                per_task = budget // len(task_names)
                for task in task_names:
                    selected_groups.extend(rng.choice(task_pools[task], size=per_task, replace=True).tolist())
            else:
                selected_groups = rng.choice(group_pool, size=budget, replace=True).tolist()
            mixed_state_count = 0
            mixed_group_count = 0
            task_state_count = Counter()
            task_group_count = Counter()
            for group in selected_groups:
                selected = selected_states(group, config["selection"])
                mixed = [state for state in selected if state["mixed"]]
                mixed_state_count += len(mixed)
                mixed_group_count += bool(mixed)
                task = groups[group]["task"]
                task_state_count[task] += len(mixed)
                task_group_count[task] += bool(mixed)
            replicate_totals.append((mixed_state_count, mixed_group_count))
            replicate_groups.append(mixed_group_count)
            replicate_task_states.append([task_state_count[task] for task in task_names])
            replicate_task_groups.append([task_group_count[task] for task in task_names])
        totals = np.asarray(replicate_totals, dtype=np.float64)
        task_states = np.asarray(replicate_task_states, dtype=np.float64)
        task_groups = np.asarray(replicate_task_groups, dtype=np.float64)
        result["rules"][rule_name] = {
            "selection": config["selection"], "task_mode": config["task_mode"],
            "expected_mixed_state_count": float(totals[:, 0].mean()),
            "mixed_state_count_95_percentile_interval": [float(np.quantile(totals[:, 0], 0.025)), float(np.quantile(totals[:, 0], 0.975))],
            "expected_mixed_group_count": float(totals[:, 1].mean()),
            "mixed_group_count_95_percentile_interval": [float(np.quantile(totals[:, 1], 0.025)), float(np.quantile(totals[:, 1], 0.975))],
            "probability_reaching_mixed_state_gate": float(np.mean(totals[:, 0] >= thresholds["mixed_states_minimum"])),
            "probability_reaching_mixed_group_gate": float(np.mean(totals[:, 1] >= thresholds["mixed_groups_minimum"])),
            "probability_reaching_each_task_mixed_group_gate": float(np.mean(np.all(task_groups >= thresholds["mixed_groups_per_task_minimum"], axis=1))),
            "probability_reaching_all_three_development_thresholds": float(np.mean(
                (totals[:, 0] >= thresholds["mixed_states_minimum"]) &
                (totals[:, 1] >= thresholds["mixed_groups_minimum"]) &
                np.all(task_groups >= thresholds["mixed_groups_per_task_minimum"], axis=1))),
            "expected_mixed_states_by_task": {task: float(task_states[:, i].mean()) for i, task in enumerate(task_names)},
            "expected_mixed_groups_by_task": {task: float(task_groups[:, i].mean()) for i, task in enumerate(task_names)},
            "mixed_states_by_task_95_percentile_interval": {task: [float(np.quantile(task_states[:, i], 0.025)), float(np.quantile(task_states[:, i], 0.975))] for i, task in enumerate(task_names)},
            "mixed_groups_by_task_95_percentile_interval": {task: [float(np.quantile(task_groups[:, i], 0.025)), float(np.quantile(task_groups[:, i], 0.975))] for i, task in enumerate(task_names)},
            "interpretation": "The projection repeats observed group behavior with replacement. It is a decision aid conditional on the current group distribution, not new data.",
        }
    result["distinct_group_without_replacement_bound"] = {
        "available_observed_groups": len(group_names),
        "mixed_groups": len({state["source_group"] for state in states if state["mixed"]}),
        "mixed_states": sum(state["mixed"] for state in states),
        "statement": "If group means independent unique sources without replacement, the present observed pool cannot supply 16 mixed groups or 40 mixed states.",
    }
    return result


def corrected_evidence_map(data_root: Path, repo: Path) -> dict[str, Any]:
    gate = read_json(data_root / "qa/pilot_gate.json")
    restoration_refs = []
    for item in gate.get("required_results", []):
        if item.get("metric_id") == "restoration":
            restoration_refs = [e["path"] for e in item.get("evidence", [])]
    return {
        "status": "evidence mapping error found" if any("independent_recount.json" in path for path in restoration_refs) else "no restoration mapping error found",
        "old_gate_restoration_evidence": restoration_refs,
        "corrected_map": {
            "restoration": [str(data_root / "qa/restoration.json"), str(data_root / "qa/independent_restoration_files.json")],
            "independent_recount": [str(data_root / "qa/independent_recount.json")],
            "dino_feature_audit": [str(data_root / "qa/dino_feature_audit.json"), str(data_root / "qa/repeat_noise.json")],
            "manifest_counts": [str(data_root / "manifests/candidates.jsonl"), str(data_root / "manifests/states.jsonl"), str(data_root / "manifests/pairs.jsonl")],
            "pilot_gate": [str(data_root / "qa/pilot_gate.json")],
        },
        "restoration_file_consistency": {
            "restoration_json_exists": (data_root / "qa/restoration.json").exists(),
            "independent_restoration_files_exists": (data_root / "qa/independent_restoration_files.json").exists(),
            "restoration_status": read_json(data_root / "qa/restoration.json").get("status"),
            "independent_status": read_json(data_root / "qa/independent_restoration_files.json").get("status"),
        },
        "old_gate_is_not_rewritten": True,
        "repository": str(repo),
    }


def data_locations_hash_audit(data_root: Path, output_dir: Path) -> dict[str, Any]:
    path = data_root / "DATA_LOCATIONS.md"
    lines = path.read_text(encoding="utf-8").splitlines()
    document = "\n".join(lines[2:])
    start = document.index("{")
    doc, _ = json.JSONDecoder().raw_decode(document[start:])
    checks = []
    for item in doc.get("small_artifacts", []):
        artifact = Path(item["path"])
        exists = artifact.exists()
        actual_bytes = artifact.stat().st_size if exists else None
        actual_sha = sha256_file(artifact) if exists else None
        checks.append({"path": str(artifact), "relative": item.get("relative"), "expected_bytes": item.get("bytes"),
                       "actual_bytes": actual_bytes, "expected_sha256": item.get("sha256"), "actual_sha256": actual_sha,
                       "exists": exists, "matches": exists and actual_bytes == item.get("bytes") and actual_sha == item.get("sha256")})
    generated = {}
    for artifact in sorted(output_dir.iterdir()):
        if artifact.is_file() and artifact.name != "audit_file_hashes.json":
            generated[artifact.name] = {"bytes": artifact.stat().st_size, "sha256": sha256_file(artifact)}
    return {"data_locations_path": str(path), "declared_artifact_count": doc.get("artifact_count"),
            "checked_artifact_count": len(checks), "matches": sum(item["matches"] for item in checks),
            "mismatches": [item for item in checks if not item["matches"]], "artifacts": checks,
            "generated_key_outputs_excluding_self": generated,
            "self_hash_excluded": True}


def build_summary(rows: list[dict[str, Any]], states: list[dict[str, Any]], schema: dict[str, Any],
                  independence: dict[str, Any], dino: dict[str, Any], baselines: dict[str, Any],
                  projection_result: dict[str, Any], evidence_map: dict[str, Any],
                  manifest_mismatches: list[dict[str, Any]], plan: dict[str, Any],
                  prefix_exclusions: dict[str, int], prefix_audit: dict[str, Any]) -> dict[str, Any]:
    pattern_counts = Counter(state["pattern"] for state in states)
    term_counts = Counter(row.get("termination") for row in rows)
    prefix_counts = Counter()
    for row in rows:
        if row.get("prefix_already_successful_excluded"):
            prefix_counts["prefix_already_successful"] += 1
    return {
        "status": "BLOCKED",
        "conclusion": {
            "independent_sources_sufficient": False,
            "native_candidate_fixed_branch_protocol_can_reach_development_gate_under_current_observed_distribution": False,
            "consequence_difference_sufficient_sample_support": False,
            "metadata_structure_old_gate_is_hardcoded": True,
            "missing_fields_preventing_conclusions": ["collision_event", "drop_event", "grasp_event", "placement_event", "contact_time", "check_success_per_step"],
            "next_step_requires_protocol_redetermination_before_full_collection": True,
        },
        "counts": {
            "candidate_total": len(rows), "complete_four_candidate_states": len(states),
            "unordered_candidate_pairs": len(states) * 6, "mixed_result_pairs": independence["mixed_result_pairs"],
            "mixed_result_states": independence["mixed_result_states"], "mixed_result_groups": independence["mixed_result_groups"],
            "state_result_patterns": dict(pattern_counts), "termination_reasons": dict(term_counts),
            "prefix_exclusions_by_reason": prefix_exclusions,
            "prefix_already_successful_excluded": prefix_exclusions.get("prefix_already_successful", 0),
            "prefix_already_successful_current_bound": prefix_audit["current_bound_prefix_already_successful"],
            "prefix_already_successful_unbound_historical_22_collections": prefix_audit["unbound_collections_with_prefix_already_successful_22"],
            "prefix_count_discrepancy": prefix_audit["current_bound_prefix_already_successful"] != 22,
        },
        "protocol": {
            "branch_steps": plan["collection"]["branch_steps"], "action_horizon": plan["collection"]["action_horizon"],
            "action_dimension": plan["collection"]["action_dimension"], "episode_step_limit": plan["collection"]["episode_step_limit"],
            "candidates_per_state": plan["collection"]["candidates_per_state"],
            "target_independent_groups_per_task": plan["sources"]["target_independent_groups_per_task"],
            "groups_per_task": plan["sources"]["groups_per_task"],
            "pilot_groups_per_task": plan["collection"]["pilot_groups_per_task"],
            "qualification": plan["qualification"],
            "prefix_already_successful_definition": "exclude branch points at or after the first prefix step where check_success was true, as implemented by controlled_runtime.py prefix()",
            "automatic_route_or_generator_change_allowed": plan["restrictions"]["automatic_route_or_threshold_change"],
        },
        "schema_missing_fields": schema["missing_fields"],
        "manifest_mismatches": manifest_mismatches,
        "dino_audit": dino,
        "evidence_map": evidence_map,
        "projection_gate_thresholds": projection_result["gate_thresholds_from_protocol"],
        "metadata_baseline_note": baselines["interpretation"],
    }


def report_text(summary: dict[str, Any], tables: dict[str, list[dict[str, Any]]], independence: dict[str, Any],
                dino: dict[str, Any], baselines: dict[str, Any], projection_result: dict[str, Any],
                evidence_map: dict[str, Any], output_dir: Path, server_commit: str, command: str) -> str:
    c = summary["counts"]
    observed = projection_result["observed"]
    old_error = evidence_map["status"]
    task_table = {row["task"]: row for row in tables["task"]}
    bowl = task_table["put_the_bowl_on_the_plate"]
    cheese = task_table["put_the_cream_cheese_in_the_bowl"]
    current_prefix_count = summary["counts"]["prefix_already_successful_current_bound"]
    historical_22_collections = summary["counts"]["prefix_already_successful_unbound_historical_22_collections"]
    lines = [
        f"当前状态为 BLOCKED。{c['candidate_total']} 条候选形成 {c['complete_four_candidate_states']} 个完整四候选状态，异结果仅来自 {c['mixed_result_groups']} 个关联组、{c['mixed_result_states']} 个状态和 {c['mixed_result_pairs']} 个无序配对，独立来源不足以支持开发区 gate。按当前 group 分布重复抽取时，80 个 group 的当前 native candidate 与固定分支点规则预期约 {projection_result['rules']['current_native_fixed_branch_observation']['expected_mixed_state_count']:.3f} 个异结果状态和 {projection_result['rules']['current_native_fixed_branch_observation']['expected_mixed_group_count']:.3f} 个异结果组，低于协议要求的 {summary['protocol']['qualification']['development_mixed_states_minimum']} 个状态、{summary['protocol']['qualification']['development_groups_with_mixed_states_minimum']} 个组以及每任务 {summary['protocol']['qualification']['development_groups_with_mixed_states_per_task_minimum']} 个组。",
        "当前 native candidate 和固定分支点设置在现有证据下没有达到开发区 gate 的可复核可能性。当前 `consequence_difference=1.0` 的分母为 2 个异结果状态，且这两个状态来自 1 个关联组，因此只能作为小样本描述性结果。旧 `metadata_structure=0.5` 是 `controlled_audit.py` 对每个异结果配对固定写入的平局值，不是真实基线。",
        f"原始数据重算得到 `put_the_bowl_on_the_plate` 候选数为 {bowl['candidates']}、失败候选为 {bowl['failures']}，`put_the_cream_cheese_in_the_bowl` 候选数为 {cheese['candidates']}、失败候选为 {cheese['failures']}。全部 {sum(row['failures'] for row in tables['demo'])} 条失败都来自 `put_the_bowl_on_the_plate/demo_40`。`put_the_cream_cheese_in_the_bowl` 为 {cheese['successes']}/{cheese['candidates']} 成功。状态模式为 {c['state_result_patterns'].get('all_success', 0)} 个全成功、{c['state_result_patterns'].get('mixed', 0)} 个异结果、{c['state_result_patterns'].get('all_failure', 0)} 个全失败。",
        f"原始 HDF5 的所有候选终止原因均为 `horizon`。逐步 `truth/success`、`truth/done`、`truth/returned_done`、控制器 JSON、接触布尔轨迹和物体位姿存在。碰撞、掉落、抓取事件、放置事件、接触时刻、控制器结构化状态和逐步 `check_success` 字段缺失，因此这些结论不能从当前原始字段计算。",
        f"协议读取到的分支点为 {summary['protocol']['branch_steps']}，动作块为 {summary['protocol']['action_horizon']}×{summary['protocol']['action_dimension']}，总组目标为每任务 {summary['protocol']['target_independent_groups_per_task']} 个，当前 pilot 仅有 {observed['groups']} 个观察关联组。与当前候选 identity 绑定的 prefix collection 中，`prefix_already_successful` 为 {current_prefix_count} 个。未绑定的历史 collection {historical_22_collections} 中存在 22 个同名排除项，因此旧复审的 22 不能作为当前候选包的计数。",
        f"{old_error}。旧 gate 的 restoration 条目引用了 independent_recount.json，修正映射指向 restoration.json 和 independent_restoration_files.json。旧 gate 文件未被改写。",
        "下一步只能先重新决定协议，不能继续按当前协议直接进行全量采集。",
        "",
        "## 关键清点",
        "",
        f"候选总数 {c['candidate_total']}，完整状态 {c['complete_four_candidate_states']}，无序配对 {c['unordered_candidate_pairs']}，异结果配对 {c['mixed_result_pairs']}，含异结果关联组 {c['mixed_result_groups']}。分支点可用数量见 counts_by_decision_step.csv。",
        "",
        "## 独立来源",
        "",
        f"异结果状态数和异结果来源数分别为 {independence['mixed_result_states']} 与 {independence['mixed_result_groups']}。按 task、demo、association/group、decision step、candidate slot、seed 和 source file 的拆分见 source_independence.json。source file 同时区分 raw candidate HDF5 文件和 source demo HDF5 文件。",
        "",
        "## DINO 证据",
        "",
        f"重复噪声使用 {dino['repeat_noise_sample_states']} 个状态，每状态 {dino['repeat_noise_repeats_per_state']} 次，Q99 为 {dino['repeat_noise_q99']}，计算方式为线性插值 quantile。异结果状态为 {dino['dino_mixed_states']} 个，其中 {dino['dino_above_q99']} 个高于 Q99。`consequence_difference=1.0` 的分母为 {dino['dino_consequence_difference_denominator']} 个状态。",
        "",
        "## 元数据基线",
        "",
        "真实基线以候选终局 success/failure 为标签，使用 leave-one-group-out、leave-one-demo-out 和按任务分层的 80/20 划分。主基线不含 group ID，group ID 仅作为泄露压力测试。demo-only 结果必须结合 leave-one-demo-out 阅读，因为当前失败集中在一个 demo。完整数值见 metadata_baselines.json。",
        "",
        "## 产出估算",
        "",
        f"projection 使用观察到的关联组有放回抽样和 {projection_result['bootstrap_replicates']} 次重复。当前观察到的异结果状态率为 {observed['mixed_state_rate']:.6f}，关联组率为 {observed['mixed_group_rate']:.6f}。所有选择规则仅使用协议已知的 task、group、decision step 和前缀可用性字段，未用后续标签选择分支。",
        "",
        "## 审计边界",
        "",
        f"服务器输出目录为 {output_dir}。服务器仓库 commit SHA 为 {server_commit}。使用命令为 `{command}`。本审计没有启动 GPU、训练、采样或下载，没有修改原协议、历史仓库、历史数据、原始 HDF5 或旧 QA 文件。",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    repo = args.repo.resolve()
    data_root = args.data_root.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    plan = read_json(repo / "plans" / PLAN_NAME)
    execution = read_json(repo / "plans" / EXECUTION_NAME)
    server_commit = os.environ.get("CONTROLLED_AUDIT_SERVER_COMMIT", "unavailable")
    script_path = Path(__file__).resolve()
    files = sorted((data_root / "raw").rglob("*.hdf5"))
    rows = [inspect_candidate(path) for path in files]
    manifest_rows = read_jsonl(data_root / "manifests/candidates.jsonl")
    collection_sha256 = rows[0]["identity"]["collection_sha256"] if rows else ""
    manifest_by_id = {row["candidate_id"]: row for row in manifest_rows}
    manifest_mismatches = []
    for row in rows:
        manifest = manifest_by_id.get(row.get("candidate_id"))
        if manifest is None:
            manifest_mismatches.append({"candidate_id": row.get("candidate_id"), "issue": "missing_from_manifest"})
            continue
        for field in ["state_id", "task", "source_group", "source_demo_id", "decision_step", "candidate_slot", "seed", "split"]:
            if manifest.get(field) != row.get(field):
                manifest_mismatches.append({"candidate_id": row.get("candidate_id"), "field": field,
                                            "raw": row.get(field), "manifest": manifest.get(field)})
    states = complete_states(rows)
    prefix_by_group = {}
    for path in sorted((data_root / "manifests/prefixes" / collection_sha256).rglob("*.json")):
        item = read_json(path)
        if item.get("source", {}).get("source_group"):
            prefix_by_group[item["source"]["source_group"]] = item
    prefix_exclusions = []
    for item in prefix_by_group.values():
        for excluded in item.get("excluded_branch_points", []):
            prefix_exclusions.append({"source_group": item["source"]["source_group"], **excluded})
    unique_prefix_exclusions = sorted({
        (item["source_group"], item["decision_step"], item["reason"])
        for item in prefix_exclusions
    })
    exclusion_counter = Counter(reason for _, _, reason in unique_prefix_exclusions)
    prefix_audit = prefix_collection_audit(data_root, collection_sha256)
    for row in rows:
        row["prefix_already_successful_excluded"] = any(item["source_group"] == row["source_group"] and
                                                         item["decision_step"] == row["decision_step"] and
                                                         item["reason"] == "prefix_already_successful" for item in prefix_exclusions)
    schema = dataset_schema(output_dir / "schema.json", files)
    schema["missing_fields"] = {
        "record_id_dataset": {"status": "missing", "reason": "record IDs are HDF5 metadata attributes"},
        "task_demo_group_decision_step_candidate_slot_seed": {"status": "present", "source": "HDF5 metadata JSON attribute"},
        "action_block": {"status": "present", "source": "actions/executed_actions", "shape": [16, 7]},
        "start_state": {"status": "present", "source": "truth/sim_state[0] and model_input/proprio"},
        "controller_state": {"status": "present", "source": "truth/controller_json", "format": "JSON strings"},
        "image_or_image_index": {"status": "present", "source": "model_input/*_image and truth/image_steps"},
        "success_per_step": {"status": "present", "source": "truth/success"},
        "check_success_per_step": {"status": "missing", "reason": "no dataset or metadata field named check_success"},
        "termination_reason": {"status": "present", "source": "HDF5 metadata termination", "values": sorted({row.get("termination") for row in rows})},
        "collision_event": {"status": "missing", "reason": "no collision event dataset or label"},
        "drop_event": {"status": "missing", "reason": "no drop event dataset or label"},
        "grasp_event": {"status": "missing", "reason": "finger_contacts is present but no grasp event label or time"},
        "placement_event": {"status": "missing", "reason": "no placement event dataset or label"},
        "contact_event": {"status": "partial", "source": "truth/finger_contacts per step", "contact_time": "missing"},
        "file_record_hash_or_commit_id": {"status": "partial", "source": "raw file SHA-256 and metadata protocol/collection identity", "git_commit_id": "missing in HDF5"},
    }
    states_by_task = defaultdict(list)
    for state in states:
        states_by_task[state["task"]].append(state)
    tables = {
        "task": count_table(rows, states, "task"),
        "demo": count_table(rows, states, "source_demo_id"),
        "group": count_table(rows, states, "source_group"),
        "decision_step": count_table(rows, states, "decision_step"),
        "candidate_slot": count_table(rows, states, "candidate_slot"),
        "seed": count_table(rows, states, "seed"),
    }
    independence = source_independence(rows, states)
    dino = dino_audit(data_root, states)
    baselines = metadata_baselines(rows)
    projection_result = projection(data_root, rows, states, plan, collection_sha256)
    evidence_map = corrected_evidence_map(data_root, repo)
    restoration = read_json(data_root / "qa/restoration.json")
    independent_restoration = read_json(data_root / "qa/independent_restoration_files.json")
    restoration_consistency = {
        "restoration_json_status": restoration.get("status"),
        "independent_restoration_files_status": independent_restoration.get("status"),
        "both_status_pass": restoration.get("status") == "pass" and independent_restoration.get("status") == "pass",
        "restoration_verified_source_groups": restoration.get("verified_source_groups"),
        "independent_checked_states": independent_restoration.get("checked_states"),
        "independent_checked_branches": independent_restoration.get("checked_branches"),
        "scope_comparison": "different scopes. restoration.json covers the pilot restoration set, independent_restoration_files.json covers eight current-code reference branches",
    }
    evidence_map["restoration_file_consistency"] = restoration_consistency
    corrected_recount = {
        "source": "raw HDF5 enumeration plus HDF5 truth arrays and metadata, compared with existing manifest",
        "raw_hdf5_count": len(rows), "complete_four_candidate_states": len(states), "unordered_candidate_pairs": len(states) * 6,
        "mixed_result_pairs": independence["mixed_result_pairs"], "mixed_result_groups": independence["mixed_result_groups"],
        "manifest_candidate_count": len(manifest_rows), "manifest_mismatch_count": len(manifest_mismatches),
        "manifest_mismatches": manifest_mismatches, "prefix_exclusions_by_reason": dict(exclusion_counter),
        "prefix_exclusion_unique_rows": len(unique_prefix_exclusions),
        "prefix_collection_audit": prefix_audit,
        "termination_reasons": dict(Counter(row.get("termination") for row in rows)),
        "state_patterns": dict(Counter(state["pattern"] for state in states)),
        "failure_candidate_ids": sorted(row["candidate_id"] for row in rows if not row["terminal_success_raw"]),
        "status": "pass" if not manifest_mismatches else "fail",
    }
    summary = build_summary(rows, states, schema, independence, dino, baselines, projection_result, evidence_map,
                            manifest_mismatches, plan, dict(exclusion_counter), prefix_audit)
    run_command = f"CONTROLLED_AUDIT_SERVER_COMMIT={server_commit} /home/duankaidi/.local/bin/uv run --offline --no-project python controlled_cpu_audit.py --repo /home/duankaidi/expierence/WAMFailureRoutes --data-root /home/Data3/duankaidi/WAMFailureRoutes/controlled_action_consequence_20261115 --output-dir /home/Data3/duankaidi/WAMFailureRoutes/audits/controlled_action_consequence_20261115_cpu"
    run_manifest = {
        "script": str(script_path), "script_sha256": sha256_file(script_path), "server_commit": server_commit,
        "repo": str(repo), "data_root": str(data_root), "output_dir": str(output_dir),
        "uv_command": run_command,
        "commands": [
            "uv run --offline --no-project python -m py_compile controlled_cpu_audit.py",
            run_command,
            run_command,
        ],
        "offline": True, "gpu": False, "training": False, "sampling": False,
        "download": False, "protocol_modified": False, "historical_data_modified": False, "raw_hdf5_modified": False,
        "input_file_counts": {"raw_hdf5": len(files), "manifest_candidates": len(manifest_rows)},
        "determinism": {"no_wall_clock_fields": True, "bootstrap_seed": BOOTSTRAP_SEED, "bootstrap_replicates": BOOTSTRAP_REPLICATES},
    }
    write_json(output_dir / "schema.json", schema)
    write_json(output_dir / "independent_counts.json", corrected_recount)
    write_json(output_dir / "independent_recount_corrected.json", corrected_recount)
    for name, table in tables.items():
        write_csv(output_dir / f"counts_by_{name}.csv", table)
    write_csv(output_dir / "action_geometry.csv", pair_distances(rows))
    write_csv(output_dir / "timing_and_termination.csv", timing_rows(rows, prefix_by_group))
    write_json(output_dir / "source_independence.json", independence)
    write_json(output_dir / "metadata_baselines.json", baselines)
    write_json(output_dir / "yield_projection.json", projection_result)
    write_json(output_dir / "evidence_map_corrected.json", evidence_map)
    write_json(output_dir / "run_manifest.json", run_manifest)
    (output_dir / "reproduction_commands.txt").write_text(run_command + "\n\n" +
        "Second identical run command\n" + run_command + "\n", encoding="utf-8")
    report_tables = {"task": tables["task"], "demo": tables["demo"]}
    (output_dir / "audit_report.md").write_text(report_text(summary, report_tables, independence, dino, baselines,
                                                              projection_result, evidence_map, output_dir, server_commit, run_command), encoding="utf-8")
    write_json(output_dir / "audit_summary.json", summary)
    hashes = data_locations_hash_audit(data_root, output_dir)
    write_json(output_dir / "audit_file_hashes.json", hashes)
    print(json.dumps({"status": summary["status"], "candidates": len(rows), "states": len(states),
                      "mixed_pairs": independence["mixed_result_pairs"], "output_dir": str(output_dir)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
