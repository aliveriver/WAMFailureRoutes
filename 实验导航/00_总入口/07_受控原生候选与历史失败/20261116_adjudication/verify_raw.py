"""Read-only targeted adjudication. Run via uv on the existing CPU environment."""
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import h5py
import numpy as np

ROOT = Path("/srv/wam/data/WAMFailureRoutes/controlled_action_consequence_20261115")
REPO = Path("/srv/wam/code/WAMFailureRoutes")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


rows = [json.loads(s) for s in (ROOT / "manifests/candidates.jsonl").read_text().splitlines() if s]
prefixes = {}
states = defaultdict(list)
issues = []
checks = Counter()
task_counts = defaultdict(Counter)
candidate_results = []
controller_keys = None
for row in rows:
    cid = row["candidate_id"]
    with h5py.File(row["data_file"], "r") as f:
        meta = json.loads(f.attrs["metadata"])
        for field in ("candidate_id", "state_id", "source_group", "source_demo_id",
                      "task", "decision_step", "candidate_slot", "identity", "prefix"):
            if meta[field] != row[field]:
                issues.append([cid, "manifest_metadata_mismatch", field])
        p = meta["prefix"]
        path = Path(p["actions_file"])
        if path not in prefixes:
            with np.load(path, allow_pickle=False) as a:
                actions = a["actions"].copy()
                sim_states = a["sim_states"].copy()
                success = a["success"].copy()
            sibling = read(path.with_suffix(".json"))
            digest = sha(path)
            if digest != p["actions_sha256"] or sibling != p:
                issues.append([cid, "prefix_hash_or_metadata_mismatch"])
            prefixes[path] = {
                "actions": actions, "sim_states": sim_states, "metadata": p,
                "sha256": digest,
                "first_success_step": next((i + 1 for i, x in enumerate(success) if x), None),
            }
        saved = prefixes[path]
        step = meta["decision_step"]
        if np.array_equal(f["actions/prefix"][:], saved["actions"][:step]):
            checks["prefix_action_content_equal"] += 1
        else:
            issues.append([cid, "prefix_content_mismatch"])
        if np.array_equal(f["truth/sim_state"][0], saved["sim_states"][step]):
            checks["branch_start_matches_prefix"] += 1
        else:
            issues.append([cid, "branch_start_mismatch"])
        success = f["truth/success"][:].astype(bool)
        first = next((step + i + 1 for i, x in enumerate(success) if x), None)
        terminal = bool(success.any())
        if first == meta["first_success_absolute_step"] and terminal == meta["terminal_success"]:
            checks["success_and_first_success_recomputed"] += 1
        else:
            issues.append([cid, "success_mismatch"])
        controllers = [json.loads(x) for x in f["truth/controller_json"][:]]
        keys = set.intersection(*(set(x) for x in controllers))
        controller_keys = keys if controller_keys is None else controller_keys & keys
        if len(controllers) == len(f["truth/sim_state"]) == len(success) + 1:
            checks["controller_json_parse_and_length"] += 1
        else:
            issues.append([cid, "controller_or_success_length_mismatch"])
        contacts = f["truth/finger_contacts"][:]
        first_contact = next((i for i, x in enumerate(contacts) if np.any(x)), None)
        result = {k: meta[k] for k in ("candidate_id", "state_id", "task", "source_group",
                                      "source_demo_id", "split", "decision_step", "candidate_slot")}
        result.update(success=terminal, first_success_absolute_step=first,
                      first_observed_finger_contact_relative_step=first_contact,
                      prefix_actions_file=str(path), prefix_actions_sha256=saved["sha256"])
        states[meta["state_id"]].append(result)
        candidate_results.append(result)
        task_counts[meta["task"]]["candidates"] += 1
        task_counts[meta["task"]]["successes" if terminal else "failures"] += 1

state_results = []
for sid, members in sorted(states.items()):
    if len(members) != 4 or {m["candidate_slot"] for m in members} != set(range(4)):
        issues.append([sid, "incomplete_candidate_set"])
    successes = sum(x["success"] for x in members)
    item = {k: members[0][k] for k in ("state_id", "task", "source_group", "source_demo_id", "split", "decision_step")}
    item.update(successes=successes, failures=len(members) - successes,
                mixed=0 < successes < len(members),
                mixed_pairs=successes * (len(members) - successes))
    state_results.append(item)

prefix_records = []
for path, saved in sorted(prefixes.items()):
    p = saved["metadata"]
    prefix_records.append({
        "source_group": p["source"]["source_group"], "task": p["source"]["task"],
        "source_demo_id": p["source"]["source_demo_id"],
        "actions_file": str(path), "actions_sha256": saved["sha256"],
        "directory_collection_sha256": path.parent.name,
        "frozen_identity_collection_sha256": p["identity"]["collection_sha256"],
        "available_steps": p["available_steps"],
        "excluded_branch_points": p["excluded_branch_points"],
        "first_success_step": saved["first_success_step"],
        "prefix_steps": len(saved["actions"]),
    })
groups = {r["source_group"] for r in rows}
mixed = [s for s in state_results if s["mixed"]]
sources = read(ROOT / "manifests/sources.json")
source_counts = defaultdict(Counter)
for source in sources["rows"]:
    source_counts[source["task"]][source["split"]] += 1
result = {
    "scope": "Read-only raw HDF5 and actually referenced prefixes; no GPU, simulation, training or test access.",
    "root": str(ROOT),
    "issues": issues,
    "counts": {
        "candidates": len(rows), "successes": sum(r["success"] for r in candidate_results),
        "failures": sum(not r["success"] for r in candidate_results),
        "groups": len(groups), "states": len(states), "mixed_states": len(mixed),
        "mixed_groups": len({s["source_group"] for s in mixed}),
        "mixed_pairs": sum(s["mixed_pairs"] for s in mixed),
        "prefix_files": len(prefix_records),
        "available_branch_points": sum(len(p["available_steps"]) for p in prefix_records),
        "excluded_branch_points": sum(len(p["excluded_branch_points"]) for p in prefix_records),
        "candidate_partitions": dict(Counter(r["split"] for r in rows)),
        "state_patterns": dict(Counter("mixed" if s["mixed"] else "all_success" if s["successes"] == 4 else "all_failure" for s in state_results)),
    },
    "checks": dict(checks),
    "controller_fields_present_in_every_frame": sorted(controller_keys),
    "task_counts": {k: dict(v) for k, v in task_counts.items()},
    "source_partition_counts": {k: dict(v) for k, v in source_counts.items()},
    "source_initial_groups_in_inventory": len({r["source_group"] for r in sources["rows"]}),
    "source_inventory_scope": "Initial-state association groups; actual branch-state union remains required for uncollected sources.",
    "prefix_records": prefix_records,
    "state_results": state_results,
    "candidate_results": candidate_results,
    "evidence_sha256": {
        str(p): sha(p) for p in [
            ROOT / "manifests/candidates.jsonl", ROOT / "manifests/sources.json",
            ROOT / "qa/collection_identity.json",
            REPO / "controlled_common.py", REPO / "controlled_runtime.py",
            REPO / "controlled_cpu_audit.py",
        ]
    },
}
print(json.dumps(result, indent=2, sort_keys=True))
