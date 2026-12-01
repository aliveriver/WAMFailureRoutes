"""Independently audit candidate- and pair-level metadata baselines."""

import argparse
from collections import defaultdict
import hashlib
import itertools
import json
from pathlib import Path

import h5py


def file_hash(path: Path) -> str:
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def accuracy(labels, predictions):
    if not labels:
        return {"n": 0, "accuracy": None, "balanced_accuracy": None}
    positives = sum(labels)
    negatives = len(labels) - positives
    true_positive = sum(prediction and label for label, prediction in zip(labels, predictions))
    true_negative = sum(not prediction and not label for label, prediction in zip(labels, predictions))
    true_positive_rate = true_positive / positives if positives else None
    true_negative_rate = true_negative / negatives if negatives else None
    balanced = ((true_positive_rate + true_negative_rate) / 2
                if true_positive_rate is not None and true_negative_rate is not None else None)
    return {"n": len(labels), "accuracy": (true_positive + true_negative) / len(labels),
            "balanced_accuracy": balanced, "successes": positives, "failures": negatives}


def folds(records, kind):
    field = {"leave_one_group_out": "source_group", "leave_one_demo_out": "source_demo_id"}[kind]
    units = sorted({record[field] for record in records})
    result = []
    for unit in units:
        train = [index for index, record in enumerate(records) if record[field] != unit]
        test = [index for index, record in enumerate(records) if record[field] == unit]
        result.append((f"{field}={unit}", train, test))
    return result


def candidate_baseline(records, fields, fold_kind):
    labels = [record["label"] for record in records]
    predictions = [None] * len(records)
    fold_reports = []
    for fold_name, train_indices, test_indices in folds(records, fold_kind):
        train_labels = [labels[index] for index in train_indices]
        prior = sum(train_labels) / len(train_labels) if train_labels else 0.5
        table = defaultdict(list)
        for index in train_indices:
            key = tuple(records[index][field] for field in fields)
            table[key].append(labels[index])
        for index in test_indices:
            values = table.get(tuple(records[index][field] for field in fields))
            predictions[index] = sum(values) / len(values) if values else prior
        test_labels = [labels[index] for index in test_indices]
        test_predictions = [predictions[index] >= 0.5 for index in test_indices]
        test_scores = [predictions[index] for index in test_indices]
        fold_reports.append({"fold": fold_name, "train_n": len(train_indices),
                             "test_n": len(test_indices), "unseen_feature_keys": sum(
                                 tuple(records[index][field] for field in fields) not in table
                                 for index in test_indices),
                             "metrics": accuracy(test_labels, test_predictions),
                             "train_successes": sum(train_labels),
                             "test_successes": sum(test_labels),
                             "test_scores": test_scores})
    hard_predictions = [score >= 0.5 for score in predictions]
    return {"feature_fields": fields, "split": fold_kind,
            "metrics": accuracy(labels, hard_predictions), "fold_count": len(fold_reports),
            "folds": fold_reports, "predictions_are_out_of_fold": True}


def collect_records(root: Path):
    records = []
    errors = []
    identities = []
    for commit_path in sorted((root / "manifests/commits").glob("*.json")):
        try:
            commit = read_json(commit_path)
            identities.append(commit["identity"])
            data_entry = commit["data"]
            manifest_entry = commit["manifest"]
            data_path = (root / data_entry["path"]).resolve()
            manifest_path = (root / manifest_entry["path"]).resolve()
            if root.resolve() not in data_path.parents or root.resolve() not in manifest_path.parents:
                raise ValueError("artifact path escapes data root")
            if file_hash(data_path) != data_entry["sha256"]:
                raise ValueError("raw HDF5 hash mismatch")
            if file_hash(manifest_path) != manifest_entry["sha256"]:
                raise ValueError("manifest hash mismatch")
            manifest = read_json(manifest_path)
            with h5py.File(data_path, "r") as handle:
                metadata = json.loads(handle.attrs["metadata"])
                truth_success = bool(handle["truth/success"][:].any())
            for field in ("candidate_id", "state_id", "source_group", "source_demo_id",
                          "task", "decision_step", "candidate_slot", "seed", "partition",
                          "family", "severity", "terminal_success"):
                if manifest.get(field) != metadata.get(field):
                    raise ValueError(f"metadata mismatch for {field}")
            if truth_success != bool(manifest["terminal_success"]):
                raise ValueError("truth success mismatch")
            records.append({
                "candidate_id": manifest["candidate_id"],
                "state_id": manifest["state_id"],
                "source_group": manifest["source_group"],
                "source_demo_id": manifest["source_demo_id"],
                "task": manifest["task"],
                "decision_step": manifest["decision_step"],
                "candidate_slot": manifest["candidate_slot"],
                "seed": manifest["seed"],
                "partition": manifest["partition"],
                "pilot": bool(manifest["pilot"]),
                "family": manifest["family"],
                "severity": manifest["severity"],
                "label": bool(manifest["terminal_success"]),
                "data_path": str(data_path),
            })
        except Exception as error:
            errors.append({"commit": str(commit_path), "error": repr(error)})
    if identities and any(identity != identities[0] for identity in identities[1:]):
        errors.append({"error": "multiple collection identities"})
    return records, errors, identities[0] if identities else None


def audit(root: Path):
    records, errors, identity = collect_records(root)
    by_state = defaultdict(list)
    for record in records:
        by_state[record["state_id"]].append(record)
    states = []
    pairs = []
    for state_id, members in sorted(by_state.items()):
        if len(members) != 4 or {member["candidate_slot"] for member in members} != {0, 1, 2, 3}:
            continue
        members = sorted(members, key=lambda record: record["candidate_slot"])
        state = {"state_id": state_id, "source_group": members[0]["source_group"],
                 "task": members[0]["task"], "candidate_ids": [m["candidate_id"] for m in members],
                 "successes": sum(member["label"] for member in members)}
        state["mixed"] = 0 < state["successes"] < 4
        states.append(state)
        for left, right in itertools.combinations(members, 2):
            pairs.append({"state_id": state_id, "left": left["candidate_id"],
                          "right": right["candidate_id"], "mixed": left["label"] != right["label"],
                          "same_family": left["family"] == right["family"],
                          "same_severity": left["severity"] == right["severity"],
                          "same_task": left["task"] == right["task"],
                          "same_decision_step": left["decision_step"] == right["decision_step"]})
    labels = [record["label"] for record in records]
    majority = [sum(labels) >= len(labels) / 2] * len(labels) if labels else []
    candidate_output = {
        "unit": "candidate branch",
        "n": len(records),
        "successes": sum(labels),
        "failures": len(labels) - sum(labels),
        "majority_baseline": accuracy(labels, majority),
        "baselines": {},
    }
    baseline_fields = {
        "task_only": ["task"],
        "demo_only": ["source_demo_id"],
        "decision_step_only": ["decision_step"],
        "candidate_slot_only": ["candidate_slot"],
        "seed_only": ["seed"],
        "task_step_slot_seed": ["task", "decision_step", "candidate_slot", "seed"],
        "full_without_group_id": ["task", "source_demo_id", "decision_step", "candidate_slot",
                                   "seed", "partition", "pilot", "family", "severity"],
    }
    for name, fields in baseline_fields.items():
        candidate_output["baselines"][name] = {
            split: candidate_baseline(records, fields, split)
            for split in ("leave_one_group_out", "leave_one_demo_out")
        }
    mixed_pairs = [pair for pair in pairs if pair["mixed"]]
    same_pairs = [pair for pair in pairs if not pair["mixed"]]
    tie_pairs = [pair for pair in pairs if pair["same_family"] and pair["same_severity"]]
    pair_output = {
        "unit": "unordered candidate pair",
        "all_pairs": len(pairs),
        "mixed_pairs": len(mixed_pairs),
        "same_outcome_pairs": len(same_pairs),
        "mixed_groups": len({state["source_group"] for state in states if state["mixed"]}),
        "metadata_fields": ["family", "severity"],
        "same_family_rate": sum(pair["same_family"] for pair in pairs) / len(pairs) if pairs else None,
        "same_severity_rate": sum(pair["same_severity"] for pair in pairs) / len(pairs) if pairs else None,
        "declared_tie_rule": "score 0.5 when family and severity match",
        "tie_pair_count": len(tie_pairs),
        "mixed_pairs_under_tie_rule": sum(pair in mixed_pairs for pair in tie_pairs),
        "mixed_pair_tie_rate": (sum(pair in tie_pairs for pair in mixed_pairs) / len(mixed_pairs)
                                 if mixed_pairs else None),
        "mixed_pair_score": 0.5 if mixed_pairs and all(pair in tie_pairs for pair in mixed_pairs) else None,
        "interpretation": "Pair-level score is descriptive. Candidate-level baselines and pair-level mixed counts have separate denominators.",
    }
    result = {
        "status": "pass" if records and not errors else "fail",
        "identity": identity,
        "collection_scope": "all committed pilot HDF5 files",
        "errors": errors,
        "candidate_level": candidate_output,
        "pair_level": pair_output,
        "complete_states": len(states),
        "state_patterns": {str(count): sum(state["successes"] == count for state in states) for count in range(5)},
        "independent_code": {"path": str(Path(__file__).resolve()), "sha256": file_hash(Path(__file__))},
    }
    target = root / "qa/metadata_audit.json"
    temporary = target.with_suffix(".partial.json")
    temporary.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(target)
    print(json.dumps({"status": result["status"], "candidates": len(records),
                      "complete_states": len(states), "mixed_pairs": len(mixed_pairs),
                      "mixed_groups": pair_output["mixed_groups"]}, ensure_ascii=False))
    if errors:
        raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    audit(args.root)


if __name__ == "__main__":
    main()
