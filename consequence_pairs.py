"""Strict CPU pair audit, using only train/eval trajectory contents."""
import hashlib
import itertools
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import h5py
import numpy as np
import yaml

from consequence_storage import ROOT, dump, sha, prune_completed_smoke_optimizers

LEGACY = Path("/home/duankaidi/expierence/CureWM")
DATA = Path("/home/Data3/duankaidi/WAMFailureRoutes/legacy_curewm/data/multitask/full")


def fingerprint(*arrays):
    h = hashlib.sha256()
    for a in arrays:
        a = np.asarray(a)
        h.update(str((a.shape, a.dtype.str)).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def read_lines(path):
    rows = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        match = re.search(r'"split"\s*:\s*"([^"]+)"', line)
        if match is None:
            raise RuntimeError("Index row lacks an explicit split")
        if match[1] == "test":
            row = {"split": "test"}
            for key in ("task", "source_demo_id", "initial_state_sha256", "bddl_sha256"):
                value = re.search(r'"' + key + r'"\s*:\s*("(?:[^"\\]|\\.)*")', line)
                if value is None:
                    raise RuntimeError("Sealed association metadata missing")
                row[key] = json.loads(value[1])
            rows.append(row)
        else:
            rows.append(json.loads(line))
    return rows


def main():
    prune_completed_smoke_optimizers()
    protocol = yaml.safe_load(Path("consequence_protocol.yaml").read_text())
    if not (ROOT / "migration_status.json").exists():
        raise RuntimeError("Copy verification must finish before pairing audit")
    config = json.loads((LEGACY / "configs/diagnosis_collection.json").read_text())
    tasks = {r["task"]: r for r in config["tasks"]}
    records, sealed_metadata, exclusions = [], [], []
    for index in sorted(DATA.glob("*/index.jsonl")):
        for row in read_lines(index):
            if row["split"] == "test":
                # Only association identifiers; never access test outcomes or HDF5.
                sealed_metadata.append({k: row[k] for k in (
                    "task", "source_demo_id", "initial_state_sha256", "bddl_sha256")})
                continue
            if row["split"] not in ("train", "eval", "evaluation"):
                continue
            if row.get("status") not in (None, "success"):
                continue
            row["split"] = "eval" if row["split"] == "evaluation" else row["split"]
            path = Path(row["trajectory"])
            if path.is_absolute():
                path = DATA / row["task"] / "episodes" / path.name
            else:
                path = index.parent / path
            row["path"] = str(path)
            records.append(row)
    task_hashes = {}
    copied_hashes = {r["target"]: r.get("sha256") for r in
                     (json.loads(line) for line in (ROOT / "migration_verified.jsonl").read_text().splitlines())}
    for name, row in tasks.items():
        task_hashes[name] = sha(Path(row["bddl"]))
        if task_hashes[name] != row["bddl_sha256"]:
            raise RuntimeError("Task asset changed")
    by_source = defaultdict(list)
    for row in records:
        by_source[row["source_demo_id"]].append(row)
    # Initial-state metadata detects protected associations without test content.
    sealed = {(r["task"], r["bddl_sha256"], r["initial_state_sha256"]) for r in sealed_metadata}
    states, candidates, raw_arrays, state_histories = {}, {}, {}, {}
    physical_state_sources = defaultdict(set)
    fields = ("task", "language", "environment_variant", "seed", "bddl_sha256",
              "initial_state_sha256", "source_sha256")
    candidate_occurrences = defaultdict(list)
    for source, episodes in sorted(by_source.items()):
        times = sorted({int(e["intervention_t"]) for e in episodes if e["intervention_t"] is not None})
        nominal = next((e for e in episodes if e["family"] == "nominal"), None)
        if nominal is None:
            exclusions.append({"source": source, "reason": "no_nominal_reference"})
            continue
        association = (nominal["task"], nominal["bddl_sha256"], nominal["initial_state_sha256"])
        if association in sealed:
            exclusions.append({"source": source, "reason": "protected_test_initial_association"})
            continue
        loaded = []
        for row in episodes:
            with h5py.File(row["path"], "r") as h:
                meta = json.loads(h.attrs["metadata"])
                if any(meta.get(k) != row.get(k) for k in fields):
                    raise RuntimeError(f"Index/HDF5 metadata mismatch: {row['path']}")
                if row["bddl_sha256"] != task_hashes[row["task"]]:
                    raise RuntimeError("Episode/task mapping mismatch")
                source_asset = DATA.parents[1] / "source" / (row["task"] + "_demo.hdf5")
                if copied_hashes.get(str(source_asset)) != row["source_sha256"]:
                    raise RuntimeError("Original demonstration asset hash mismatch")
                if h.attrs["alignment"] != "observation[t] precedes actions[t]; terminal observation stored separately":
                    raise RuntimeError("Unknown temporal convention")
                arrays = {k: h[k][:] for k in ("actions", "sim_states", "proprio", "success_steps")}
                if len(arrays["sim_states"]) != len(arrays["actions"]) + 1:
                    raise RuntimeError("Incomplete full state trace")
                if bool(h.attrs["success"]) != bool(arrays["success_steps"].any()) or bool(row["success"]) != bool(h.attrs["success"]):
                    raise RuntimeError("Execution label mismatch")
                arrays["terminal"] = all("terminal_" + k in h for k in ("primary_images_jpeg", "wrist_images_jpeg"))
                loaded.append((row, arrays))
        reference = next(a for e, a in loaded if e["family"] == "nominal")
        for t in times:
            eligible = []
            for row, a in loaded:
                reason = None
                if t + 16 > len(a["actions"]) or (t + 16 == len(a["actions"]) and not a["terminal"]):
                    reason = "incomplete_fixed_horizon"
                elif any(row.get(k) != nominal.get(k) for k in fields):
                    reason = "configuration_or_reset_mismatch"
                elif not np.array_equal(a["sim_states"][:t + 1], reference["sim_states"][:t + 1]):
                    reason = "state_or_history_not_exact"
                elif not np.array_equal(a["actions"][:t], reference["actions"][:t]):
                    reason = "controller_execution_prefix_not_exact"
                elif not np.array_equal(a["proprio"][t], reference["proprio"][t]):
                    reason = "proprio_not_exact"
                if reason:
                    exclusions.append({"source": source, "path": row["path"], "t": t, "reason": reason})
                    continue
                eligible.append((row, a))
            if len(eligible) < 2:
                continue
            # Indexing hash is followed by exact numerical equality.
            state_hash = fingerprint(reference["sim_states"][t])
            physical_key = nominal["task"] + nominal["bddl_sha256"] + state_hash
            physical_state_sources[physical_key].add(source)
            prefix_hash = fingerprint(reference["actions"][:t], reference["sim_states"][:t + 1])
            reset_key = str(tuple(nominal[k] for k in fields))
            state_id = hashlib.sha256((physical_key + prefix_hash + reset_key).encode()).hexdigest()
            if state_id in raw_arrays and not np.array_equal(raw_arrays[state_id], reference["sim_states"][t]):
                raise RuntimeError("State fingerprint collision")
            if state_id in state_histories:
                previous_states, previous_actions = state_histories[state_id]
                if not np.array_equal(previous_states, reference["sim_states"][:t + 1]) or not np.array_equal(previous_actions, reference["actions"][:t]):
                    raise RuntimeError("Prefix fingerprint collision")
            else:
                state_histories[state_id] = (
                    reference["sim_states"][:t + 1].copy(), reference["actions"][:t].copy())
            raw_arrays[state_id] = reference["sim_states"][t].copy()
            state = states.setdefault(state_id, {
                "state_id": state_id, "task": nominal["task"], "t": t,
                "raw_state_sha256": state_hash, "candidate_ids": [],
                "prefix_sha256": prefix_hash, "reference_path": nominal["path"],
                "sources": [], "splits": [], "controller": "not_serialized_identical_reset_and_complete_prefix",
                "fields_compared": ["sim_states_entire_prefix", "proprio_at_query", "actions_entire_prefix", *fields],
                "atol": 0, "rtol": 0,
            })
            if source not in state["sources"]:
                state["sources"].append(source)
            if nominal["split"] not in state["splits"]:
                state["splits"].append(nominal["split"])
            for row, a in eligible:
                action = a["actions"][t:t + 16].copy()
                action_hash = fingerprint(action)
                cid = hashlib.sha256((state_id + action_hash).encode()).hexdigest()
                existing = candidates.get(cid)
                if existing and not np.array_equal(raw_arrays[cid], action):
                    raise RuntimeError("Candidate fingerprint collision")
                endpoint = a["sim_states"][t + 16]
                endpoint_key = cid + "_endpoint"
                endpoint_consistent = endpoint_key not in raw_arrays or np.array_equal(raw_arrays[endpoint_key], endpoint)
                raw_arrays.setdefault(endpoint_key, endpoint.copy())
                raw_arrays[cid] = action
                candidate_occurrences[cid].append({
                    "path": row["path"], "success": bool(row["success"]), "family": row["family"],
                    "severity": row["severity"], "source": source, "t": t,
                })
                candidates.setdefault(cid, {
                    "candidate_id": cid, "state_id": state_id, "task": row["task"],
                    "t": t, "future_t": t + 16, "action_sha256": action_hash,
                    "path": row["path"], "language": row["language"],
                    "observation_path": state["reference_path"],
                    "endpoint_consistent": True,
                })
                candidates[cid]["endpoint_consistent"] &= endpoint_consistent
                if cid not in state["candidate_ids"]:
                    state["candidate_ids"].append(cid)
    parent = {s: s for s in by_source}

    def find(s):
        while parent[s] != s:
            parent[s] = parent[parent[s]]
            s = parent[s]
        return s

    for state in states.values():
        for source in state["sources"][1:]:
            parent[find(source)] = find(state["sources"][0])
    for sources in physical_state_sources.values():
        sources = sorted(sources)
        for source in sources[1:]:
            parent[find(source)] = find(sources[0])
    initial_associations = defaultdict(set)
    for source, episodes in by_source.items():
        for row in episodes:
            initial_associations[(row["task"], row["bddl_sha256"], row["initial_state_sha256"])].add(source)
    for sources in initial_associations.values():
        sources = sorted(sources)
        for source in sources[1:]:
            parent[find(source)] = find(sources[0])
    components = defaultdict(list)
    for source in by_source:
        components[find(source)].append(source)
    group_split = {}
    for root, sources in components.items():
        splits = {r["split"] for source in sources for r in by_source[source]}
        group_split[root] = "eval" if "eval" in splits else "train"
    conflicts = []
    statistics_path = DATA.parents[2] / "models/libero/statistics.json"
    statistics = json.loads(statistics_path.read_text())
    # The installed Cosmos loader selects the single dataset's action extrema.
    if "actions_min" not in statistics:
        if len(statistics) != 1:
            raise RuntimeError("Inspect installed statistics selection before continuing")
        statistics = next(iter(statistics.values()))
    low, high = np.asarray(statistics["actions_min"]), np.asarray(statistics["actions_max"])
    model_conditions = {}
    for cid, c in candidates.items():
        occurrences = candidate_occurrences[cid]
        outcomes = {o["success"] for o in occurrences}
        c["occurrences"] = occurrences
        c["success"] = next(iter(outcomes)) if len(outcomes) == 1 else None
        if len(outcomes) != 1:
            conflicts.append(cid)
            exclusions.append({"candidate_id": cid, "reason": "same_state_action_conflicting_continuation_labels"})
        if not c["endpoint_consistent"]:
            c["success"] = None
            exclusions.append({"candidate_id": cid, "reason": "same_state_action_different_endpoint"})
        root = find(occurrences[0]["source"])
        c["association_group"] = root
        c["split"] = group_split[root]
        unclipped = 2 * (raw_arrays[cid] - low) / np.maximum(high - low, 1e-8) - 1
        normalized = np.clip(unclipped, -1, 1).astype(np.float32)
        model_conditions[cid] = normalized
        c["model_action_sha256"] = fingerprint(normalized)
        c["clipped_fraction"] = float(np.mean(unclipped != np.clip(unclipped, -1, 1)))
        c["clip_max"] = float(np.max(np.abs(unclipped - np.clip(unclipped, -1, 1))))
    pairs = []
    for sid, state in states.items():
        ids = sorted(cid for cid in state["candidate_ids"] if candidates[cid]["success"] is not None)
        for a, b in itertools.combinations(ids, 2):
            ca, cb = candidates[a], candidates[b]
            assert ca["split"] == cb["split"] and ca["association_group"] == cb["association_group"]
            if np.array_equal(model_conditions[a], model_conditions[b]):
                exclusions.append({"candidate1": a, "candidate2": b, "reason": "identical_normalized_model_actions"})
                continue
            pairs.append({
                "pair_id": hashlib.sha256((a + b).encode()).hexdigest(), "state_id": sid,
                "candidate1": a, "candidate2": b, "split": ca["split"], "task": ca["task"],
                "association_group": ca["association_group"],
                "families1": sorted({o["family"] for o in ca["occurrences"]}),
                "families2": sorted({o["family"] for o in cb["occurrences"]}),
                "severities1": sorted({o["severity"] for o in ca["occurrences"]}),
                "severities2": sorted({o["severity"] for o in cb["occurrences"]}),
                "outcome": "success_success" if ca["success"] and cb["success"] else
                           "failure_failure" if not ca["success"] and not cb["success"] else "mixed",
            })
    used = {p[k] for p in pairs for k in ("candidate1", "candidate2")}
    train_actions = [raw_arrays[cid][:, :6] for cid in used if candidates[cid]["split"] == "train"]
    train_std = np.std(np.concatenate(train_actions), axis=0) if train_actions else np.ones(6)
    train_std = np.maximum(train_std, 1e-8)
    for p in pairs:
        a, b = raw_arrays[p["candidate1"]], raw_arrays[p["candidate2"]]
        p["continuous_distance"] = float(np.sqrt(np.mean(((a[:, :6] - b[:, :6]) / train_std) ** 2)))
        p["gripper_disagreement"] = float(np.mean(a[:, 6] != b[:, 6]))
    train_dist = [p["continuous_distance"] for p in pairs if p["split"] == "train"]
    near_threshold = float(np.median(train_dist)) if train_dist else None
    for p in pairs:
        p["near"] = near_threshold is not None and p["continuous_distance"] <= near_threshold and p["gripper_disagreement"] == 0
    counts, passed = {}, True
    for split in ("train", "eval"):
        ps = [p for p in pairs if p["split"] == split]
        cs = {p[k] for p in ps for k in ("candidate1", "candidate2")}
        ss = {p["state_id"] for p in ps}
        sources = {o["source"] for c in cs for o in candidates[c]["occurrences"]}
        counts[split] = {
            "sources": len(sources), "association_groups": len({p["association_group"] for p in ps}),
            "independent_states": len(ss),
            "unique_trajectories": len({o["path"] for c in cs for o in candidates[c]["occurrences"]}),
            "canonical_candidate_trajectories": len({candidates[c]["path"] for c in cs}),
            "unique_candidates": len(cs), "pairs": len(ps), "outcomes": dict(Counter(p["outcome"] for p in ps)),
            "tasks": len({p["task"] for p in ps}), "near_pairs": sum(p["near"] for p in ps),
            "near_outcomes": dict(Counter(p["outcome"] for p in ps if p["near"])),
            "candidate_reuse_histogram": dict(Counter(Counter(p[k] for p in ps for k in ("candidate1", "candidate2")).values())),
            "task_pairs": dict(Counter(p["task"] for p in ps)),
            "candidate_family_coverage": dict(Counter(
                family for c in cs for family in {o["family"] for o in candidates[c]["occurrences"]})),
            "candidate_severity_coverage": dict(Counter(
                severity for c in cs for severity in {o["severity"] for o in candidates[c]["occurrences"]})),
            "action_distance_quantiles": np.quantile(
                [p["continuous_distance"] for p in ps], [0, .25, .5, .75, 1]).tolist() if ps else None,
            "gripper_disagreement_quantiles": np.quantile(
                [p["gripper_disagreement"] for p in ps], [0, .5, 1]).tolist() if ps else None,
        }
        required = protocol["qualification"]
        gates = {
            "sources": len(sources) >= required[f"{split}_min_sources"],
            "association_groups": counts[split]["association_groups"] >= required[f"{split}_min_association_groups"],
            "states": len(ss) >= required[f"{split}_min_independent_states"],
            "mixed": sum(p["outcome"] == "mixed" for p in ps) >= required[f"{split}_min_mixed_outcome_pairs"],
            "tasks": counts[split]["tasks"] >= required[f"{split}_min_tasks"],
        }
        counts[split]["qualification"] = gates
        passed = passed and all(gates.values())
    for name, values in (("pairs.jsonl", pairs), ("candidates.jsonl", list(candidates.values())),
                         ("states.jsonl", list(states.values())), ("pair_exclusions.jsonl", exclusions)):
        with (ROOT / name).open("w") as stream:
            for value in values:
                stream.write(json.dumps(value) + "\n")
    dump("pair_audit.json", {
        "status": "qualified" if passed else "stopped_insufficient_pairs",
        "audit_code_sha256": sha(Path(__file__)),
        "protocol_sha256": sha(Path("consequence_protocol.yaml")),
        "counts": counts, "conflicting_candidate_labels": len(conflicts),
        "near_threshold": near_threshold, "train_continuous_action_std": train_std.tolist(),
        "test_hdf5_opened": 0, "test_labels_accessed": False,
        "sealed_association_metadata_rows": len(sealed_metadata),
        "split_conflict_rule": "union_sources_and_exact_states_eval_priority_test_initial_associations_excluded",
        "split_moves": [{"source": source, "old": by_source[source][0]["split"], "new": group_split[find(source)]}
                        for source in by_source if by_source[source][0]["split"] != group_split[find(source)]],
        "missing": ["controller_state_not_serialized",
                    "controller_equivalence_uses_recorded_reset_and_full_prefix_evidence"],
        "sim_state_layout": "installed_robosuite_MjSimState_flatten_time_qpos_qvel_na_equals_zero",
        "normalization_statistics_sha256": sha(statistics_path),
        "clipping_policy": "retain_with_recorded_clipping_exclude_model_input_identical_pairs",
        "controller_equivalence": "identical_reset_seed_initial_asset_and_entire_action_and_sim_state_prefix",
        "exclusions": dict(Counter(e["reason"] for e in exclusions)),
        "label_scope": "real_executed_episode_any_success_under_recorded_continuation_not_16step_causality",
        "equivalence_code_sha256": {
            str(p): sha(p) for p in (
                LEGACY / "scripts/collect_pilot.py",
                Path("/home/duankaidi/LIBERO-plus/liberoplus/liberoplus/envs/env_wrapper.py"),
                Path("/home/duankaidi/LIBERO-plus/.venv/lib/python3.10/site-packages/robosuite/utils/binding_utils.py"),
                Path("/home/duankaidi/LIBERO-plus/.venv/lib/python3.10/site-packages/robosuite/robots/robot.py"),
            )
        },
    })
    print(json.dumps(json.loads((ROOT / "pair_audit.json").read_text()), indent=2))


if __name__ == "__main__":
    main()
