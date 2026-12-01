from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATE = "20261116"
NAME = "libero_spatial_action_consequence_20261116"
LOCAL_DELIVERY = ROOT / "outputs" / NAME
DATA_ROOT = "/home/Data3/duankaidi/WAMFailureRoutes/" + NAME
SIM_ROOT = "/home/duankaidi/LIBERO-plus"
REPO_ROOT = "/home/duankaidi/expierence/WAMFailureRoutes"
CORE_TASKS = [
    "pick_up_the_black_bowl_between_the_plate_and_the_ramekin_and_place_it_on_the_plate",
    "pick_up_the_black_bowl_from_table_center_and_place_it_on_the_plate",
    "pick_up_the_black_bowl_in_the_top_drawer_of_the_wooden_cabinet_and_place_it_on_the_plate",
    "pick_up_the_black_bowl_next_to_the_cookie_box_and_place_it_on_the_plate",
    "pick_up_the_black_bowl_next_to_the_plate_and_place_it_on_the_plate",
    "pick_up_the_black_bowl_next_to_the_ramekin_and_place_it_on_the_plate",
    "pick_up_the_black_bowl_on_the_cookie_box_and_place_it_on_the_plate",
    "pick_up_the_black_bowl_on_the_ramekin_and_place_it_on_the_plate",
    "pick_up_the_black_bowl_on_the_stove_and_place_it_on_the_plate",
    "pick_up_the_black_bowl_on_the_wooden_cabinet_and_place_it_on_the_plate",
]
PARTITIONS = {"fit": 4, "validation": 1, "calibration": 1, "development": 2}


def sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical(value) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()


def dump(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".partial")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def protocol(parent_sha: str | None = None) -> dict:
    if parent_sha is None:
        parent = ROOT / "plans" / "controlled_action_consequence_20261115.json"
        parent_sha = sha_file(parent) if parent.is_file() else None
    groups = []
    for task_index, task in enumerate(CORE_TASKS):
        for slot in range(8):
            partition = next(name for name, count in PARTITIONS.items() if slot < sum(PARTITIONS[x] for x in list(PARTITIONS)[:list(PARTITIONS).index(name) + 1]))
            groups.append({
                "task_index": task_index,
                "task": task,
                "source_group_slot": slot,
                "partition": partition,
                "group_id": f"{task_index:02d}_{slot:02d}",
                "status": "pending_source_inventory",
            })
    return {
        "schema_version": 1,
        "protocol_id": NAME,
        "status": "INSTALL_BLOCKED",
        "execution_authorized": False,
        "created_at": "2026-11-16",
        "question": "在同一机器人状态和历史下，不同动作为什么产生不同未来结果，并用冻结世界模型预测结果排序动作。",
        "research_scope": {
            "benchmark": "official LIBERO-Spatial",
            "core_task_count": 10,
            "core_tasks": CORE_TASKS,
            "source_policy": "official demonstrations only, source inventory before partition",
            "public_branch_rollouts": "field and collector reference only, never mixed into primary data",
            "historical_repository": "read_only",
            "formal_test": "sealed",
            "training": False,
            "optimizer_update": False,
            "full_world_model_finetuning": False,
            "frozen_cosmos_interface": "reuse current audited interface after environment verification",
        },
        "paths": {
            "local_repository": str(ROOT),
            "server_repository": REPO_ROOT,
            "simulation_root": SIM_ROOT,
            "server_data_root": DATA_ROOT,
            "local_delivery": str(LOCAL_DELIVERY),
            "historical_repository": "F:/实验/CureWM",
            "historical_data_root": "/home/Data3/duankaidi/WAMFailureRoutes",
            "legacy_controlled_root": "/home/Data3/duankaidi/WAMFailureRoutes/controlled_action_consequence_20261115",
        },
        "parent_protocol": {
            "path": "plans/controlled_action_consequence_20261115.json",
            "sha256": parent_sha,
            "usage": "provenance only, no inherited task/source records",
        },
        "source_inventory": {
            "expected_source_unit": "official LIBERO-Spatial demonstration episode linked to task, BDDL, XML and initial state",
            "required_before_partition": True,
            "groups_per_task": 8,
            "groups_total": 80,
            "partition_counts_per_task": PARTITIONS,
            "partition_counts_total": {k: v * 10 for k, v in PARTITIONS.items()},
            "partition_rule": "sort by SHA256(protocol_seed, task, source_identity) after complete inventory, then assign fixed counts",
            "outcome_dependent_selection": False,
            "source_inventory_status": "blocked_until_official_demonstrations_are_located",
        },
        "collection": {
            "proposal": "frozen Cosmos native action proposer",
            "proposal_denoising_steps": 5,
            "candidates_per_state": 4,
            "candidate_seed_rule": "SHA256(protocol_seed, source_group, decision_step, candidate_slot)",
            "candidate_slots": [0, 1, 2, 3],
            "action_shape": [16, 7],
            "decision_steps_rule": "0,16,32,...,192, only when t+16 is available and prefix is unfinished",
            "decision_steps": list(range(0, 220 - 16, 16)),
            "episode_limit": 220,
            "episode_limit_status": "verified_from_pinned_Cosmos_LIBERO_Spatial_run_libero_eval.py",
            "episode_limit_evidence": "/home/duankaidi/expierence/CureWM/third_party/cosmos-policy/cosmos_policy/experiments/robot/libero/run_libero_eval.py:173",
            "continuation": "same frozen default policy, same source/branch/absolute decision-step seed without candidate slot",
            "short_term_label": "exact observation at t+16",
            "primary_label": "any check_success true from branch start through shared episode limit",
            "terminal_padding": False,
            "save_before_successful_state": True,
            "formal_test": "sealed",
        },
        "required_fields": {
            "identity": ["protocol_sha256", "execution_sha256", "code_sha256", "task", "bddl_sha256", "xml_sha256", "attempt_id", "file_sha256"],
            "source": ["source_demo", "source_group", "partition", "initial_state", "initial_state_sha256", "actual_branch_state_sha256"],
            "state": ["decision_step", "controller_json_by_step", "python_random_state", "numpy_random_state", "model_random_state"],
            "observation": ["primary_view", "wrist_view", "proprio", "t_plus_16_observation"],
            "action": ["raw_action", "executed_action", "model_action", "clipping_statistics", "candidate_seed"],
            "trajectory": ["16_step_trace", "continuation_trace", "object_pose", "contact_bools", "check_success", "done", "returned_done"],
        },
        "pilot": {
            "groups_per_task": 2,
            "groups_total": 20,
            "source_partition": "fit",
            "all_eligible_decision_steps": True,
            "maximum_states": 260,
            "maximum_candidate_branches": 1040,
            "timing_probe_complete_branches": 8,
            "gate": {"mixed_pairs_minimum": 50, "mixed_source_groups_minimum": 8},
            "status_if_complete_but_gate_fails": "PILOT_BLOCKED",
            "status_if_complete_and_gate_passes": "PILOT_PASS",
            "status_if_source_or_runtime_missing": "PILOT_INCOMPLETE",
        },
        "development_gate": {
            "development_group_denominator": 20,
            "mixed_states_minimum": 40,
            "mixed_source_groups_minimum": 16,
            "tasks_with_mixed_source_group_minimum": 8,
            "source_group_denominator_fixed": True,
            "valid_state_definition": "declared source_group and decision_step with eligibility, one branch start, four complete candidates, actions, labels, views and hashes",
            "mixed_state_definition": "four primary labels contain both success and failure",
            "mixed_pairs_definition": "k*(4-k) unordered candidate pairs for k successes",
            "mixed_source_group_definition": "one predeclared source_group with at least one mixed valid state",
        },
        "resources": {
            "preferred_gpu": "RTX 4090",
            "single_gpu_task": True,
            "cuda_visible_devices_required": True,
            "nvidia_smi_before_every_gpu_child": True,
            "gpu_hour_caps": {"restore_and_pilot": None, "full_collection": None, "encoding": None},
            "gpu_hour_caps_policy": "unbounded_by_user_instruction, retain per-job timestamps and storage guards",
            "storage_cap_gib": 128,
            "training": False,
        },
        "groups": groups,
        "collection_authorization": "separate execution file, currently false",
        "final_status_vocabulary": ["INSTALL_BLOCKED", "PILOT_INCOMPLETE", "PILOT_BLOCKED", "PILOT_PASS", "FULL_COLLECTION_IN_PROGRESS", "FULL_COLLECTION_BLOCKED", "FULL_COLLECTION_COMPLETE"],
    }


def write_protocol() -> None:
    p = protocol()
    plan_path = ROOT / "plans" / f"{NAME}.json"
    dump(plan_path, p)
    execution = {
        "schema_version": 1,
        "protocol_path": str(plan_path),
        "plan_sha256": sha_file(plan_path),
        "data_root": DATA_ROOT,
        "execution_authorized": False,
        "authorized_scope": [],
        "training": False,
        "final_test": False,
        "reason": "inventory and installation are blocked by missing official demonstrations and renderer/ImageMagick verification",
        "issued_at": "2026-11-16",
    }
    dump(ROOT / "plans" / f"{NAME}.execution.json", execution)
    schema = {
        "schema_version": 1,
        "record_type": "candidate_branch",
        "required_groups": ["identity", "source", "state", "observation", "action", "trajectory"],
        "integrity": {"atomic_commit": True, "sha256": True, "no_terminal_padding": True},
        "primary_outcome": "any check_success true from branch start through episode limit",
        "short_term_outcome": "exact t+16 observation and label reported separately",
    }
    dump(ROOT / "plans" / f"{NAME}.schema.json", schema)


def read_text(path: Path, max_bytes: int = 2_000_000) -> str:
    try:
        if path.stat().st_size > max_bytes:
            return ""
        return path.read_text(encoding="utf-8", errors="ignore")
    except (OSError, UnicodeError):
        return ""


def catalog(root: Path, out: Path) -> None:
    root = root.resolve()
    out.mkdir(parents=True, exist_ok=True)
    top = defaultdict(lambda: {"files": 0, "bytes": 0, "directories": 0, "symlinks": 0, "mtime_min": None, "mtime_max": None})
    entries = []
    suffixes = {".json", ".jsonl", ".md", ".txt", ".yaml", ".yml", ".py", ".sh", ".log", ".csv", ".toml"}
    reference_hits = Counter()
    text_files = []
    for directory, dirs, files in os.walk(root, followlinks=False):
        dirs[:] = sorted(d for d in dirs if not (Path(directory) / d).is_symlink())
        directory_path = Path(directory)
        for name in sorted(files):
            path = directory_path / name
            try:
                st = path.lstat()
            except OSError as exc:
                entries.append({"path": str(path), "error": repr(exc)})
                continue
            rel = path.relative_to(root)
            top_name = rel.parts[0] if rel.parts else "."
            item = top[top_name]
            item["files"] += 1
            item["bytes"] += st.st_size
            item["symlinks"] += int(path.is_symlink())
            mtime = st.st_mtime_ns
            item["mtime_min"] = mtime if item["mtime_min"] is None else min(item["mtime_min"], mtime)
            item["mtime_max"] = mtime if item["mtime_max"] is None else max(item["mtime_max"], mtime)
            entries.append({"path": str(path), "relative_path": str(rel), "bytes": st.st_size, "mtime_ns": mtime, "mode": st.st_mode, "symlink": path.is_symlink()})
            if path.suffix.lower() in suffixes:
                text_files.append(path)
    for directory, dirs, files in os.walk(root, followlinks=False):
        top_name = Path(directory).relative_to(root).parts[0] if Path(directory) != root and Path(directory).relative_to(root).parts else "."
        if top_name in top:
            top[top_name]["directories"] += len(dirs)
    # Reference scan is metadata-only. It records mentions by top-level folder name.
    names = list(top)
    for path in text_files:
        text = read_text(path)
        if not text:
            continue
        for name in names:
            if name in text:
                reference_hits[name] += 1
    for name, item in top.items():
        item["reference_scan_files"] = reference_hits[name]
        item["reference_status"] = "mentioned_in_metadata" if reference_hits[name] else "no_metadata_mention_found"
        item["mtime_min_iso"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime((item["mtime_min"] or 0) / 1e9))
        item["mtime_max_iso"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime((item["mtime_max"] or 0) / 1e9))
    inventory = {
        "schema_version": 1,
        "inventory_id": "catalog_20261116",
        "root": str(root),
        "created_at_epoch": time.time(),
        "read_only": True,
        "entries": entries,
        "top_level": dict(sorted(top.items())),
        "reference_scan": {"method": "metadata suffix scan and literal top-level-name mention count", "files_scanned": len(text_files), "binary_content_not_interpreted": True},
        "protected_paths": [str(root / "controlled_action_consequence_20261115"), str(root / "legacy_curewm")],
        "active_process_check": "captured separately with ps and lock listing",
        "move_plan": {"status": "dry_run_only", "moves": [], "reason": "old reports, old manifests, and lock files require preservation"},
    }
    dump(out / "inventory.json", inventory)
    md = ["# Data3 inventory 20261116", "", f"Root `{root}`", "", "Read-only catalog. No directory was moved.", "", "|top-level|files|bytes|directories|reference status|", "|---|---:|---:|---:|---|"]
    for name, item in sorted(top.items()):
        md.append(f"|`{name}`|{item['files']}|{item['bytes']}|{item['directories']}|{item['reference_status']} ({item['reference_scan_files']} metadata files)|")
    (out / "inventory.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    path_map = {"schema_version": 1, "root": str(root), "logical_groups": {name: {"physical_path": str(root / name), "status": "preserved", "reason": "read-only inventory"} for name in sorted(top)}}
    dump(out / "path_map.json", path_map)
    hashes = {"schema_version": 1, "scope": "catalog metadata files and protected roots only", "files": {}}
    for p in sorted(out.iterdir()):
        if p.is_file() and p.name != "key_hashes.json":
            hashes["files"][p.name] = {"bytes": p.stat().st_size, "sha256": sha_file(p)}
    dump(out / "key_hashes.json", hashes)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["protocol", "catalog"])
    parser.add_argument("--root", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.command == "protocol":
        write_protocol()
    else:
        if args.root is None or args.out is None:
            parser.error("catalog requires --root and --out")
        catalog(args.root, args.out)


if __name__ == "__main__":
    main()
