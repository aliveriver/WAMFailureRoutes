"""CPU-only final audit and navigation for the fixed Spatial extension.

This module is deliberately outside the executable collection registry. It reads
the immutable pilot and revision identities and never launches a model or simulator.
"""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import itertools
import json
import os
from pathlib import Path
import subprocess


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def sha(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                    ensure_ascii=False).encode()).hexdigest()


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def evidence(path):
    path = Path(path)
    return {"path": str(path.resolve()), "sha256": sha(path), "bytes": path.stat().st_size}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def bound_file(record):
    path = Path(record["path"])
    require(sha(path) == record["sha256"], f"Bound file changed {path}")
    return path


def outcome_counts(candidates, states, denominator):
    mixed = [s for s in states if s["mixed"]]
    return {"candidates": len(candidates),
            "successes": sum(c["success"] for c in candidates),
            "failures": sum(not c["success"] for c in candidates),
            "states": len(states), "all_success_states": sum(s["success_count"] == 4 for s in states),
            "all_failure_states": sum(s["success_count"] == 0 for s in states),
            "pairs": len(states) * 6, "mixed_states": len(mixed),
            "mixed_pairs": sum(s["mixed_pair_count"] for s in mixed),
            "mixed_sources": len({s["source_group"] for s in mixed}),
            "mixed_tasks": len({s["task"] for s in mixed}),
            "sources_with_states": len({s["source_group"] for s in states}),
            "declared_sources": denominator}


def audit(root, repository):
    import h5py
    import numpy as np
    from controlled_independent import recount

    root = root.resolve()
    rev = root / "revision_20261118"
    output = rev / "final_audit"
    require(not output.exists(), "Final audit already exists, preserve it before a new audit")
    output.mkdir()
    errors = []
    try:
        summary = read(rev / "collection_summary.json")
        execution = read(rev / "collect.execution.json")
        current_identity = read(rev / "collection_identity.json")
        pilot_identity = execution["parent_pilot_identity"]
        require(summary["status"] == "complete" and summary["source_count"] == 60,
                "Collection is incomplete")
        require(summary["identity"] == current_identity, "Summary identity mismatch")
        bound_file(summary["execution"])
        restoration = read(bound_file(execution["restoration_summary"]))
        require(restoration["status"] == "pass" and restoration["complete_groups"] == 60,
                "Restoration is incomplete")
        restoration_comparisons = 0
        restoration_references = {}
        for group in restoration["groups"]:
            require(group["status"] == "pass" and len(group["evidence"]) == 16,
                    "Incomplete restoration group checkpoint")
            for item in group["evidence"]:
                report = read(bound_file(item))
                restoration_references[report["reference"]["path"]] = report["reference"]
                require(report["source_group"] == group["source_group"] and
                        len(report["checks"]) == report["steps"] + 1, "Restoration report coverage differs")
                for step, check in enumerate(report["checks"]):
                    require(all(value for field, value in check["values"].items()
                                if field not in ("primary_image", "wrist_image")),
                            "Restoration physical or used-input mismatch")
                    for stats in check["images"].values():
                        require(stats["shape_equal"] and stats["dtype_equal"] and
                                stats["actual_shape"] == stats["expected_shape"] == [224, 224, 3] and
                                stats["actual_dtype"] == stats["expected_dtype"] == "uint8" and
                                stats["max_abs_diff"] <= 1, "Restoration image mismatch")
                        if step in (0, 16) or step % 16 == 0 and step < report["steps"]:
                            require(stats["max_abs_diff"] == 0, "Used restoration frame requires sensitivity audit")
                restoration_comparisons += 1
        require(restoration_comparisons == 960, "Restoration comparison denominator differs")
        for item in restoration_references.values():
            bound_file(item)
        require(all(execution[k] is False for k in ("training", "optimizer_updates", "final_test")),
                "Execution scope changed")
        protocol_path = Path(execution["protocol_path"])
        require(sha(protocol_path) == execution["plan_sha256"], "Protocol hash changed")
        plan = read(protocol_path)
        require(plan["collection"]["episode_limit"] == 220 and
                plan["collection"]["candidates_per_state"] == 4 and
                plan["collection"]["action_shape"] == [16, 7] and
                plan["collection"]["proposal_denoising_steps"] == 5 and
                plan["collection"]["decision_steps"] == list(range(0, 193, 16)),
                "Fixed collection settings changed")
        for name, expected in execution["code"]["files"].items():
            require(sha(repository / name) == expected, f"Runtime code changed {name}")
        sources_path = root / "manifests/sources.json"
        require(sha(sources_path) == execution["source_manifest_sha256"], "Source manifest changed")
        require(sha(root / "manifests/source_hdf5_structure.json") ==
                execution["source_structure_manifest_sha256"], "Structure manifest changed")
        source_rows = read(sources_path)["rows"]
        formal_rows = read(root / "manifests/partition_manifest.json")["rows"]
        formal = {r["source_group"]: r for r in formal_rows}
        pilot_groups = {g for g, r in formal.items() if r["pilot"]}
        new_groups = set(formal) - pilot_groups
        require(len(formal) == len(formal_rows) == 80 and len(pilot_groups) == 20 and len(new_groups) == 60,
                "Fixed source denominator differs")
        require(Counter(r["partition"] for r in formal_rows) ==
                {"fit": 40, "validation": 10, "calibration": 10, "development": 20},
                "Formal partitions differ")
        require(len(source_rows) == 500 and sum(r["partition"] == "unassigned" for r in source_rows) == 420,
                "Original source inventory differs")
        binding = read(rev / "binding.json")
        require({r["source_group"] for r in binding["selected"]} == new_groups,
                "Selected sources differ from fixed remainder")

        # Run the independent normal entry-point implementation without replacing
        # the pilot's historical qa/independent_recount.json.
        independent = recount(root, 220)
        save(output / "independent_recount.json", independent)
        require(independent["status"] == "pass", "Independent raw recount failed")
        print(json.dumps({"independent": independent["status"], "counts": independent["counts"]}), flush=True)

        prefixes = {}
        disposition_paths = sorted((rev / "source_dispositions").glob("*.json"))
        dispositions = {read(p)["source_group"]: read(p) for p in disposition_paths}
        require(set(dispositions) == new_groups and len(disposition_paths) == 60,
                "New source dispositions differ")
        for group in pilot_groups:
            path = root / "manifests/prefixes" / pilot_identity["collection_sha256"] / (group + ".json")
            prefixes[group] = read(path)
        for group, item in dispositions.items():
            require(item["status"] == "disposed", f"Unfinished source {group}")
            require(item["partition"] == formal[group]["partition"] and item["task"] == formal[group]["task"],
                    f"Disposition scope mismatch {group}")
            require(not item["anomalies"], f"Source has unresolved anomalies {group}")
            prefixes[group] = item["prefix"]
        prefix_arrays = {}
        for group, prefix in prefixes.items():
            path = Path(prefix["actions_file"])
            require(sha(path) == prefix["actions_sha256"], f"Prefix hash differs {group}")
            require(prefix["source"]["source_group"] == group, f"Prefix group differs {group}")
            available = prefix["available_steps"]
            excluded = prefix["excluded_branch_points"]
            excluded_steps = [e["decision_step"] for e in excluded]
            require(len(available) == len(set(available)) and len(excluded_steps) == len(set(excluded_steps)) and
                    not set(available) & set(excluded_steps) and
                    sorted(available + excluded_steps) == list(range(0, 193, 16)),
                    f"Branch point dispositions incomplete {group}")
            with np.load(path) as handle:
                prefix_arrays[group] = {k: handle[k].copy() for k in handle.files}
            arr = prefix_arrays[group]
            for step in available:
                require(len(arr["actions"]) >= step and not arr["success"][:step].any() and
                        not arr["done"][:step].any(), f"Branch after prefix completion {group}/{step}")

        # Query logs bind the actual frozen policy observation, seed and returned
        # action block. Stored truth frames include every continuation query time.
        query_index = defaultdict(list)
        for line in (root / "logs/model_queries.jsonl").read_text().splitlines():
            query = json.loads(line)
            request = query["request"]
            query_index[(request["seed"], request["language"])].append(query)
        query_cache = {}
        query_signature_index = defaultdict(list)
        for key, queries in query_index.items():
            for query in queries:
                path = query["request"]["observation"]
                if path not in query_cache:
                    require(sha(path) == query["input_sha256"], f"Query input hash differs {path}")
                    target = query["request"]["output"]
                    require(sha(target) == query["output_sha256"], f"Query output hash differs {target}")
                    with np.load(path) as data:
                        obs = {key: [list(data[key].shape), str(data[key].dtype), hashlib.sha256(data[key].tobytes()).hexdigest()]
                               for key in data.files}
                    with np.load(target) as data:
                        actions = data["executed_actions"].copy()
                    query_cache[path] = (obs, actions)
                obs, actions = query_cache[path]
                query_signature_index[(key, json.dumps(obs, sort_keys=True, separators=(",", ":")))].append(
                    (query, path, actions))
        used_query_paths = set()

        def check_query(seed, task, observations, executed):
            observed_hashes = {key: [list(value.shape), str(value.dtype), hashlib.sha256(value.tobytes()).hexdigest()]
                               for key, value in observations.items()}
            signature = json.dumps(observed_hashes, sort_keys=True, separators=(",", ":"))
            matches = query_signature_index[(seed, task.replace("_", " ")), signature]
            for query, path, actions in matches:
                if np.array_equal(actions[:len(executed)], executed):
                    require(query["reply"]["frozen_parameters_unchanged"] is True and
                            query["reply"]["optimizer_updates"] == 0, "Frozen model invariant failed")
                    used_query_paths.add(path)
                    return
            if matches:
                raise ValueError(f"Bound model queries have no matching action for {task}/{seed}")
            raise ValueError(f"No bound model query for {task}/{seed}")

        candidates = []
        candidate_manifests = []
        by_state = defaultdict(list)
        expected_raw = set()
        all_commits = {}
        common_fields = ("primary_image", "wrist_image", "proprio")
        for commit_path in sorted((root / "manifests/commits").glob("*.json")):
            commit = read(commit_path)
            manifest_path = root / commit["manifest"]["path"]
            meta = read(manifest_path)
            group = meta["source_group"]
            require(group in formal, f"Out of scope source {group}")
            owner = formal[group]
            expected_identity = pilot_identity if owner["pilot"] else current_identity
            require(commit["identity"] == meta["identity"] == expected_identity, "Collection identity differs")
            require(all(meta[k] == owner[k] for k in ("task", "partition", "pilot", "source_demo_id",
                                                       "initial_state_sha256", "source_file_sha256")),
                    "Candidate source ownership differs")
            seed = int(digest([plan["collection"]["protocol_seed"], group, meta["decision_step"],
                               meta["candidate_slot"]])[:8], 16)
            require(meta["seed"] == seed, "Candidate seed differs")
            require(meta["state_id"] == "state_" + digest([meta["protocol_sha256"], meta["task"], group,
                                                          meta["decision_step"]])[:32], "State ID differs")
            require(meta["candidate_id"] == "candidate_" + digest([meta["protocol_sha256"], meta["task"], group,
                    meta["decision_step"], meta["candidate_slot"], seed])[:32], "Candidate ID differs")
            require(meta["decision_step"] in prefixes[group]["available_steps"], "Candidate at excluded step")
            path = (root / commit["data"]["path"]).resolve()
            require(root in path.parents, "Raw path escapes root")
            expected_raw.add(path)
            require(sha(path) == meta["data_sha256"], "Metadata raw hash differs")
            with h5py.File(path, "r") as handle:
                stored_meta = json.loads(handle.attrs["metadata"])
                require(all(meta[k] == v for k, v in stored_meta.items()), "HDF5 metadata differs from manifest")
                full = handle["actions/full_executed"][:]
                n = len(full)
                images = handle["truth/image_steps"][:].tolist()
                require(images == sorted(set(images)) and images[0] == 0 and images[-1] == n,
                        "Image step index malformed")
                expected_images = sorted(set(range(17)) | set(range(0, n + 1, 16)) | {n})
                # Older pilot files retain every rendered frame. The fixed
                # extension only requires the lossless first window, each
                # continuation query point, and the terminal frame. Extra
                # correctly indexed frames are valid historical data.
                require(set(expected_images).issubset(images), "Image time coverage differs")
                require(full.shape == (n, 7) and np.isfinite(full).all() and np.abs(full).max() <= 1,
                        "Invalid executed actions")
                require(np.array_equal(handle["actions/prefix"][:],
                                       prefix_arrays[group]["actions"][:meta["decision_step"]]), "Prefix controls differ")
                require(np.array_equal(handle["truth/sim_state"][0],
                                       prefix_arrays[group]["sim_states"][meta["decision_step"]]),
                        "Actual branch start differs from recorded prefix state")
                require(np.array_equal(handle["model_input/proprio"][:], handle["truth/proprio"][0]),
                        "Proprio model input differs")
                truth = {}
                for field in ("sim_state", "proprio", "object_pose", "finger_contacts", "controller_json"):
                    value = handle["truth/" + field][:]
                    require(len(value) == n + 1, f"Physical field temporal mismatch {field}")
                    if field != "controller_json":
                        require(np.isfinite(value).all(), f"Nonfinite truth {field}")
                    truth[field] = value
                for field in ("success", "done", "returned_done"):
                    require(handle["truth/" + field].shape == (n,) and
                            handle["truth/" + field].dtype == np.bool_, f"Invalid label {field}")
                require(not handle["truth/done"][:-1].any(), "Trajectory continues after true termination")
                success = bool(handle["truth/success"][:].any())
                first = next((meta["decision_step"] + i + 1 for i, v in enumerate(handle["truth/success"][:]) if v), None)
                require(first == meta["first_success_absolute_step"], "First success step differs")
                observed = {}
                for camera in ("primary_image", "wrist_image"):
                    dataset = handle["truth/" + camera]
                    require(dataset.shape == (len(images), 224, 224, 3) and dataset.dtype == np.uint8,
                            "RGB shape or dtype differs")
                    observed[camera] = dataset[:]
                for field in ("sim_state", "proprio", "object_pose", "finger_contacts"):
                    require(np.array_equal(truth[field][16], handle["truth/t_plus_16/" + field][:]),
                            f"Exact t+16 physical target differs {field}")
                proposal_observation = {key: handle["model_input/" + key][:] for key in common_fields}
                check_query(seed, meta["task"], proposal_observation, full[:16])
                expected_continuation = []
                for relative in range(16, n, 16):
                    absolute = meta["decision_step"] + relative
                    continuation_seed = int(digest([plan["collection"]["protocol_seed"], group,
                                                   [meta["decision_step"], absolute]])[:8], 16)
                    expected_continuation.append({"absolute_step": absolute, "seed": continuation_seed})
                    obs = {camera: observed[camera][images.index(relative)]
                           for camera in ("primary_image", "wrist_image")}
                    obs["proprio"] = truth["proprio"][relative]
                    check_query(continuation_seed, meta["task"], obs, full[relative:relative + 16])
                require(meta["continuation"] == expected_continuation, "Continuation query schedule/seed differs")
                starts = {key: hashlib.sha256(handle["model_input/" + key][:].tobytes()).hexdigest()
                          for key in common_fields}
                starts.update(prefix=hashlib.sha256(handle["actions/prefix"][:].tobytes()).hexdigest(),
                              physical=meta["actual_branch_state_sha256"], controller=meta["controller_at_start_sha256"])
                require(hashlib.sha256(truth["controller_json"][0]).hexdigest() == starts["controller"],
                        "Initial controller hash differs")
                row = {"candidate_id": meta["candidate_id"], "state_id": meta["state_id"],
                       "source_group": group, "task": meta["task"], "partition": meta["partition"],
                       "pilot": meta["pilot"], "slot": meta["candidate_slot"], "decision_step": meta["decision_step"],
                       "success": success, "starts": starts,
                       "action_sha256": hashlib.sha256(full[:16].tobytes()).hexdigest(),
                       "raw": evidence(path), "manifest": evidence(manifest_path), "commit": evidence(commit_path)}
            candidates.append(row)
            candidate_manifests.append(meta)
            by_state[row["state_id"]].append(row)
            all_commits[commit_path.name] = sha(commit_path)
            if len(candidates) % 100 == 0:
                print(json.dumps({"audited_candidates": len(candidates)}), flush=True)

        require({p.resolve() for p in (root / "raw").rglob("*.hdf5")} == expected_raw, "Orphan formal raw file")
        for name, expected in execution["formal_before"]["commits"].items():
            require(all_commits.get(name) == expected, f"Original pilot commit changed {name}")
        states = []
        pairs = []
        for sid, members in sorted(by_state.items()):
            require(len(members) == 4 and {m["slot"] for m in members} == {0, 1, 2, 3}, "Incomplete four-candidate state")
            require(len({digest(m["starts"]) for m in members}) == 1, "Common state input/history differs")
            require(len({m["action_sha256"] for m in members}) == 4, "Candidate actions collide")
            require(len({(m["source_group"], m["task"], m["partition"], m["decision_step"]) for m in members}) == 1,
                    "State source binding differs")
            successes = sum(m["success"] for m in members)
            first = members[0]
            states.append({"state_id": sid, "candidate_ids": sorted(m["candidate_id"] for m in members),
                           "source_group": first["source_group"], "task": first["task"],
                           "partition": first["partition"], "decision_step": first["decision_step"],
                           "pilot": first["pilot"], "success_count": successes, "mixed": 0 < successes < 4,
                           "mixed_pair_count": successes * (4 - successes)})
            for left, right in itertools.combinations(sorted(members, key=lambda m: m["candidate_id"]), 2):
                pairs.append({"state_id": sid, "source_group": first["source_group"],
                              "partition": first["partition"], "left": left["candidate_id"],
                              "right": right["candidate_id"], "mixed": left["success"] != right["success"]})
        new_state_ids = {s["state_id"] for s in states if not s["pilot"]}
        markers = list((rev / "state_commits").glob("*.json"))
        transactions = list((rev / "transactions").glob("*.json"))
        require({p.stem for p in markers} == {p.stem for p in transactions} == new_state_ids,
                "Unpublished transaction or state marker orphan")
        for path in markers:
            marker = read(path)
            transaction = read(bound_file(marker["intent"]))
            ids = sorted(m["candidate_id"] for m in by_state[path.stem])
            require(marker["status"] == "committed" and sorted(marker["candidate_ids"]) == ids,
                    "State transaction marker differs")
            require(transaction["identity"] == current_identity and transaction["state_id"] == path.stem,
                    "Transaction identity differs")
            require(sorted(item["metadata"]["candidate_id"] for item in transaction["items"]) == ids,
                    "Transaction candidates differ")
            for item in transaction["items"]:
                cid = item["metadata"]["candidate_id"]
                require(read(root / item["record"]["manifest"]["path"]) == item["metadata"] and
                        read(root / "manifests/commits" / (cid + ".json")) == item["record"],
                        "Transaction publication differs")
                require(not Path(item["staged_path"]).exists(), "Published raw still has staged source")
        staging = list((rev / "collection_staging").glob("*.json"))
        require(len(staging) == len(new_state_ids) * 4, "Unfinished staging record or anomaly")
        for path in staging:
            member = read(path)
            require(member["state_id"] in new_state_ids and member["candidate_id"] in independent["candidates"],
                    "Unpublished staging candidate")
        for group, prefix in prefixes.items():
            actual = {s["decision_step"] for s in states if s["source_group"] == group}
            require(actual == set(prefix["available_steps"]), f"Source disposition state coverage differs {group}")
            if group in dispositions:
                require(set(dispositions[group]["state_ids"]) ==
                        {s["state_id"] for s in states if s["source_group"] == group}, "Disposition IDs differ")
        require(len(new_state_ids) == summary["new_states"], "Collection summary state count differs")

        total = outcome_counts(candidates, states, 80)
        require((total["candidates"], total["states"], total["pairs"], total["mixed_pairs"], total["mixed_sources"]) ==
                tuple(independent["counts"][k] for k in
                      ("candidates", "complete_states", "pairs", "mixed_pairs", "mixed_groups")),
                "Independent and final recount differ")
        pilot = outcome_counts([c for c in candidates if c["pilot"]], [s for s in states if s["pilot"]], 20)
        added = outcome_counts([c for c in candidates if not c["pilot"]], [s for s in states if not s["pilot"]], 60)
        require((pilot["candidates"], pilot["states"], pilot["mixed_pairs"], pilot["mixed_sources"]) == (536, 134, 13, 3),
                "Original pilot facts differ")
        partitions = {}
        for partition in ("fit", "validation", "calibration", "development"):
            partitions[partition] = outcome_counts([c for c in candidates if c["partition"] == partition],
                [s for s in states if s["partition"] == partition],
                sum(r["partition"] == partition for r in formal_rows))
        tasks = {}
        for task in sorted({r["task"] for r in formal_rows}):
            tasks[task] = {"all": outcome_counts([c for c in candidates if c["task"] == task],
                                                [s for s in states if s["task"] == task], 8),
                          "development": outcome_counts([c for c in candidates if c["task"] == task and c["partition"] == "development"],
                                                        [s for s in states if s["task"] == task and s["partition"] == "development"], 2)}
        thresholds = plan["development_gate"]
        dev = partitions["development"]
        criteria = {"mixed_states": {"value": dev["mixed_states"], "minimum": thresholds["mixed_states_minimum"]},
                    "mixed_sources": {"value": dev["mixed_sources"], "minimum": thresholds["mixed_source_groups_minimum"]},
                    "mixed_tasks": {"value": dev["mixed_tasks"], "minimum": thresholds["tasks_with_mixed_source_group_minimum"]}}
        for row in criteria.values():
            row["pass"] = row["value"] >= row["minimum"]
        gate = {"status": "pass" if all(r["pass"] for r in criteria.values()) else "fail",
                "fixed_source_denominator": 20, "criteria": criteria, "by_task": tasks,
                "thresholds": thresholds, "training": False, "formal_test_opened": False}
        for name, value in (("candidates", candidates), ("states", states), ("pairs", pairs)):
            save(output / (name + ".json"), value)
        indexes = output / "indexes"
        indexes.mkdir()
        for name, values in (("candidates", candidate_manifests), ("states", states), ("pairs", pairs)):
            with (indexes / (name + ".jsonl")).open("w", encoding="utf-8", newline="\n") as stream:
                for value in values:
                    stream.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n")
        save(indexes / "index_hashes.json", {name: evidence(indexes / (name + ".jsonl"))
                                            for name in ("candidates", "states", "pairs")})
        source_dispositions = []
        for group, row in sorted(formal.items()):
            source_dispositions.append({"source_group": group, "task": row["task"], "partition": row["partition"],
                "pilot": row["pilot"], "available_steps": prefixes[group]["available_steps"],
                "excluded_branch_points": prefixes[group]["excluded_branch_points"],
                "state_ids": sorted(s["state_id"] for s in states if s["source_group"] == group),
                "status": "disposed", "evidence_mode": "original_pilot_prefix_and_raw_recount" if row["pilot"] else "revision_disposition_and_raw_recount"})
        save(output / "source_dispositions_80.json", source_dispositions)
        save(output / "development_gate.json", gate)
        result = {"status": "pass", "created_at": datetime.now(timezone.utc).isoformat(),
                  "data_integrity": "pass", "development_gate": gate["status"],
                  "counts": {"pilot": pilot, "added": added, "total": total}, "partitions": partitions,
                  "by_task": tasks, "formal_source_dispositions": 80, "new_source_dispositions": 60,
                  "transaction_states": len(markers), "published_staging_records": len(staging),
                  "unpublished_staging_records": 0, "orphan_raw_files": 0, "unpublished_transactions": 0,
                  "actual_frozen_queries_verified": len(used_query_paths),
                  "restoration_comparisons_verified": restoration_comparisons,
                  "test_candidate_files_opened": 0, "unassigned_sources_collected": 0,
                  "pilot_recollected": 0, "runtime_code": execution["code"],
                  "audit_code": evidence(__file__), "independent_recount_code": evidence(repository / "controlled_independent.py"),
                  "inputs": [evidence(rev / name) for name in ("collection_summary.json", "collect.execution.json", "restoration_summary.json")],
                  "raw_commit_manifest_sha256": independent["raw_manifest_sha256"], "errors": []}
        save(output / "audit_summary.json", result)
        print(json.dumps({"status": "pass", "counts": result["counts"], "development_gate": gate["status"]}), flush=True)
    except Exception as error:
        errors.append(repr(error))
        save(output / "audit_failure.json", {"status": "fail", "errors": errors, "audit_code": evidence(__file__)})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("audit",))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--repository", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    audit(args.root, args.repository)


if __name__ == "__main__":
    main()
