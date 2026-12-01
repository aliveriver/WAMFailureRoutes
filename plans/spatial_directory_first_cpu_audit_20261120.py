from __future__ import annotations

import hashlib
import itertools
import json
import math
import os
import platform
import subprocess
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import h5py
import numpy as np


HOST = "admin1-X12DPi-N-T-6"
PROJECT = Path("/home/Data3/duankaidi/WAMFailureRoutes")
ROOT = PROJECT / "libero_spatial_action_consequence_20261116"
REV = ROOT / "revision_20261118"
OUT = REV / os.environ.get("WAM_AUDIT_DIR", "directory_first_cpu_20261120")
CURRENT = ROOT
REPO = Path("/home/duankaidi/expierence/WAMFailureRoutes")
NOW = datetime.now(timezone.utc).isoformat()


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text.rstrip() + "\n", encoding="utf-8")


def run(command: list[str]) -> str:
    return subprocess.run(command, text=True, capture_output=True, check=False).stdout.strip()


def evidence(path: Path) -> dict:
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": sha256(path)} if path.is_file() else {"path": str(path), "exists": path.exists()}


def storage_snapshot(label: str) -> dict:
    df = run(["df", "-B1", "-P", str(PROJECT)]).splitlines()[-1].split()
    du = run(["du", "-sb", str(PROJECT)]).split()[0]
    root_du = run(["du", "-sb", str(ROOT)]).split()[0]
    rev_du = run(["du", "-sb", str(REV)]).split()[0]
    file_count = int(run(["bash", "-lc", f"find {PROJECT} -xdev -type f | wc -l"]))
    return {
        "label": label,
        "time": datetime.now(timezone.utc).isoformat(),
        "filesystem": df[5],
        "filesystem_bytes": int(df[1]),
        "filesystem_used_bytes": int(df[2]),
        "filesystem_available_bytes": int(df[3]),
        "current_disk_bytes": int(du),
        "experiment_root_disk_bytes": int(root_du),
        "revision_disk_bytes": int(rev_du),
        "project_file_count": file_count,
        "temporary_bytes": int(run(["du", "-sb", str(ROOT / "tmp")]).split()[0]) if (ROOT / "tmp").exists() else 0,
    }


def directory_stage() -> dict:
    paths = [
        REPO, PROJECT, ROOT, REV, ROOT / "qa", ROOT / "qa/automation_gpu_watch",
        ROOT / "qa/restoration_in_progress_20261118T1600Z", ROOT / "raw", ROOT / "manifests",
        REV / "final_audit", REV / "directory", PROJECT / "controlled_action_consequence_20261115",
    ]
    entries = []
    for path in paths:
        item = {"path": str(path), "exists": path.exists(), "is_symlink": path.is_symlink()}
        if path.exists():
            item.update({"kind": "directory" if path.is_dir() else "file", "bytes": path.stat().st_size,
                         "mtime": datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).isoformat(),
                         "du_sb_bytes": int(run(["du", "-sb", str(path)]).split()[0]),
                         "file_count": int(run(["bash", "-lc", f"find {path} -xdev -type f | wc -l"])) if path.is_dir() else 1})
        purposes = {
            str(REPO): "项目仓库代码与计划",
            str(PROJECT): "项目数据根及缓存、旧失败和历史证据",
            str(ROOT): "LIBERO-Spatial 正式数据根",
            str(REV): "revision 交付、审计和恢复记录",
            str(ROOT / "qa"): "QA、恢复和自动化监视记录",
            str(ROOT / "qa/automation_gpu_watch"): "自动化 GPU 监视历史记录（本 Goal 不启动）",
            str(ROOT / "qa/restoration_in_progress_20261118T1600Z"): "历史恢复失败证据，保持原位",
            str(ROOT / "raw"): "正式 raw HDF5，保持原位",
            str(ROOT / "manifests"): "正式 manifest 与提交索引，保持原位",
            str(REV / "final_audit"): "最新正式数据独立审计",
            str(REV / "directory"): "历史服务器导航快照，保持原位",
            str(PROJECT / "controlled_action_consequence_20261115"): "旧 controlled pilot、失败与研究证据，保持原位",
        }
        item.update({"purpose": purposes.get(str(path), "待确认用途"), "status": "retained_in_place",
                     "unique_evidence": str(path) not in {str(REPO), str(PROJECT) }})
        entries.append(item)
    broken = run(["bash", "-lc", f"find {PROJECT} -xdev -xtype l -print"]).splitlines()
    old_directory = REV / "directory"
    old_final = REV / "final_audit"
    return {"time": NOW, "host": HOST, "repository": str(REPO), "project_root": str(PROJECT),
            "entries": entries, "broken_symlinks": broken, "actual_moves": [],
            "retained_in_place": [str(p) for p in paths],
            "existing_navigation_preserved": [str(old_directory), str(old_final)],
            "reason": "本次只增加独立导航、索引和审计记录；原有目录、失败证据和受引用路径原位保留。"}


def load_data():
    candidates = json.loads((REV / "final_audit/candidates.json").read_text(encoding="utf-8"))
    states = json.loads((REV / "final_audit/states.json").read_text(encoding="utf-8"))
    sources = json.loads((REV / "delivery_20261119/source_manifests/sources.json").read_text(encoding="utf-8"))
    by_candidate = {x["candidate_id"]: x for x in candidates}
    return candidates, states, sources, by_candidate


def arr_hash(array) -> str:
    return hashlib.sha256(np.asarray(array).tobytes()).hexdigest()


def auc(y, score) -> float | None:
    y = np.asarray(y, dtype=int)
    score = np.asarray(score, dtype=float)
    positives = score[y == 1]
    negatives = score[y == 0]
    if not len(positives) or not len(negatives):
        return None
    return float((sum(float(p > n) + 0.5 * float(p == n) for p in positives for n in negatives)) / (len(positives) * len(negatives)))


def inspect_candidate(row: dict) -> dict:
    path = Path(row["raw"]["path"])
    with h5py.File(path, "r") as h:
        meta = json.loads(h.attrs["metadata"])
        primary = np.asarray(h["model_input/primary_image"][:])
        wrist = np.asarray(h["model_input/wrist_image"][:])
        proprio = np.asarray(h["model_input/proprio"][:])
        action = np.asarray(h["actions/executed_actions"][:])
        short_primary = np.asarray(h["truth/t_plus_16/primary_image"][:])
        short_wrist = np.asarray(h["truth/t_plus_16/wrist_image"][:])
        short_proprio = np.asarray(h["truth/t_plus_16/proprio"][:])
        short_state = np.asarray(h["truth/t_plus_16/sim_state"][:])
        success = np.asarray(h["truth/success"][:], dtype=bool)
        sim_state = np.asarray(h["truth/sim_state"][:])
        return {
            "candidate_id": row["candidate_id"], "state_id": row["state_id"], "source_group": row["source_group"],
            "task": row["task"], "partition": row["partition"], "slot": row["slot"], "decision_step": row["decision_step"],
            "source_demo": meta.get("source_demo"), "raw_path": str(path), "raw_sha256": row["raw"].get("sha256"),
            "source_demo_id": meta.get("source_demo_id"), "action_shape": list(action.shape),
            "action_sha256": arr_hash(action), "action_l2": float(np.linalg.norm(action)),
            "action_l1": float(np.abs(action).sum()), "action_max_abs": float(np.abs(action).max()),
            "action_mean": action.mean(axis=0).tolist(), "action_std": action.std(axis=0).tolist(),
            "gripper_mean": float(action[:, -1].mean()), "gripper_abs_mean": float(np.abs(action[:, -1]).mean()),
            "start_primary_sha256": arr_hash(primary), "start_wrist_sha256": arr_hash(wrist),
            "start_proprio_sha256": arr_hash(proprio), "start_sim_state_sha256": arr_hash(sim_state[0]),
            "t_plus_16_primary_sha256": arr_hash(short_primary), "t_plus_16_wrist_sha256": arr_hash(short_wrist),
            "t_plus_16_proprio_sha256": arr_hash(short_proprio), "t_plus_16_sim_state_sha256": arr_hash(short_state),
            "start_proprio": proprio.tolist(), "t_plus_16_proprio": short_proprio.tolist(),
            "t_plus_16_primary": short_primary, "t_plus_16_wrist": short_wrist,
            "t_plus_16_success": bool(success[15]) if len(success) > 15 else None,
            "final_success": bool(success.any()), "success_count": int(success.sum()),
            "trajectory_steps": len(success), "metadata_state_id": meta.get("state_id"),
            "metadata_candidate_id": meta.get("candidate_id"), "metadata_decision_step": meta.get("decision_step"),
        }


def compact(row: dict) -> dict:
    return {k: v for k, v in row.items() if not isinstance(v, np.ndarray)}


def state_audit(rows: list[dict], state_rows: list[dict]) -> tuple[list[dict], dict]:
    by_state = defaultdict(list)
    for row in rows:
        by_state[row["state_id"]].append(row)
    details = []
    for state in sorted(state_rows, key=lambda x: x["state_id"]):
        members = sorted(by_state[state["state_id"]], key=lambda x: x["slot"])
        if len(members) != 4:
            continue
        mixed = len({int(x["final_success"]) for x in members}) > 1
        action_diffs = []
        image_diffs = []
        proprio_diffs = []
        for a, b in itertools.combinations(members, 2):
            aa = np.asarray(a["action_mean"]) - np.asarray(b["action_mean"])
            ip = np.abs(a["t_plus_16_primary"].astype(np.int16) - b["t_plus_16_primary"].astype(np.int16))
            iw = np.abs(a["t_plus_16_wrist"].astype(np.int16) - b["t_plus_16_wrist"].astype(np.int16))
            pp = np.asarray(a["t_plus_16_proprio"]) - np.asarray(b["t_plus_16_proprio"])
            action_diffs.append({"a": a["candidate_id"], "b": b["candidate_id"], "l2": float(np.linalg.norm(aa)),
                                 "l1": float(np.abs(aa).sum()), "direction": np.sign(aa).astype(int).tolist()})
            image_diffs.append({"a": a["candidate_id"], "b": b["candidate_id"], "primary_mean_abs": float(ip.mean()),
                                "primary_max": int(ip.max()), "wrist_mean_abs": float(iw.mean()), "wrist_max": int(iw.max())})
            proprio_diffs.append({"a": a["candidate_id"], "b": b["candidate_id"], "l2": float(np.linalg.norm(pp)), "max_abs": float(np.abs(pp).max())})
        details.append({"state_id": state["state_id"], "task": state["task"], "source_group": state["source_group"],
                        "partition": state["partition"], "decision_step": state["decision_step"], "mixed": mixed,
                        "candidate_ids": [x["candidate_id"] for x in members],
                        "success_pattern": [int(x["final_success"]) for x in members],
                        "candidate_details": [compact(x) for x in members], "unordered_mixed_pairs": sum(
                            int(a["final_success"] != b["final_success"]) for a, b in itertools.combinations(members, 2)),
                        "action_pair_differences": action_diffs, "t_plus_16_observation_pair_differences": image_diffs,
                        "t_plus_16_proprio_pair_differences": proprio_diffs})
    return details, {"states": len(details), "mixed_states": sum(x["mixed"] for x in details),
                     "mixed_pairs": sum(x["unordered_mixed_pairs"] for x in details),
                     "all_success_states": sum(not x["mixed"] and all(x["success_pattern"]) for x in details),
                     "all_failure_states": sum(not x["mixed"] and not any(x["success_pattern"]) for x in details)}


def action_shortcut(rows: list[dict]) -> dict:
    y = np.array([int(x["final_success"]) for x in rows])
    numeric = {}
    for key in ["action_l2", "action_l1", "action_max_abs", "gripper_mean", "gripper_abs_mean", "decision_step", "slot"]:
        values = np.array([x[key] for x in rows], dtype=float)
        numeric[key] = {"auc_success": auc(y, values), "mean_success": float(values[y == 1].mean()) if any(y == 1) else None,
                        "mean_failure": float(values[y == 0].mean()) if any(y == 0) else None}
    dim = np.array([x["action_mean"] for x in rows], dtype=float)
    for i in range(dim.shape[1]):
        numeric[f"action_mean_dim_{i}"] = {"auc_success": auc(y, dim[:, i]), "mean_success": float(dim[y == 1, i].mean()),
                                             "mean_failure": float(dim[y == 0, i].mean())}
    categorical = {}
    for key in ["slot", "decision_step", "task", "source_group"]:
        table = {}
        for value in sorted({x[key] for x in rows}, key=str):
            subset = [x for x in rows if x[key] == value]
            table[str(value)] = {"n": len(subset), "successes": sum(x["final_success"] for x in subset),
                                 "rate": sum(x["final_success"] for x in subset) / len(subset)}
        categorical[key] = table
    return {"denominator_candidates": len(rows), "successes": int(y.sum()), "failures": int((1-y).sum()),
            "numeric_action_associations": numeric, "categorical_associations": categorical,
            "interpretation": "这些是 CPU 描述性关联，不等于后果理解；candidate slot 和来源若有差异不能当独立证据。"}


def label_audit(rows: list[dict]) -> dict:
    mismatch = [x for x in rows if x["t_plus_16_success"] != x["final_success"]]
    by_step = Counter(x["decision_step"] for x in mismatch)
    return {"denominator_candidates": len(rows), "t_plus_16_success_count": sum(x["t_plus_16_success"] for x in rows),
            "final_success_count": sum(x["final_success"] for x in rows), "short_long_mismatch_count": len(mismatch),
            "short_long_mismatch_rate": len(mismatch) / len(rows), "mismatch_by_decision_step": dict(sorted(by_step.items())),
            "t_plus_16_is_relative_branch_index": True,
            "interpretation": "最终成功标签覆盖整条分支；它不能单独证明 t+16 已发生不可逆失败。"}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=False)
    before = storage_snapshot("before_cpu_outputs")
    directory = directory_stage()
    write_json(OUT / "directory_audit.json", directory)
    write_json(OUT / "storage_snapshot_before.json", before)
    old_policy_candidates = [
        ROOT / "storage_policy.json",
        ROOT / "revision_20261118/storage_policy.json",
        PROJECT / "storage_policy.json",
    ]
    old_policy_path = next((path for path in old_policy_candidates if path.is_file()), None)
    policy = {"revision": "storage_policy_revision_20261120", "effective_at": NOW, "host": HOST,
              "project_root": str(PROJECT), "filesystem": before["filesystem"], "retained_project_limit_gib": 256,
              "retained_project_limit_bytes": 256 * 1024**3, "free_space_reserve_gib": 30,
              "authorization_source": "goal_spatial_directory_first_cpu_diagnosis_20261120.md § GPU、存储、Git 与安全规则; 用户本轮明确授权",
              "previous_policy_is_historical": True, "previous_policy_gib": 128,
              "old_policy_hash": sha256(old_policy_path) if old_policy_path else None,
              "old_policy_path": str(old_policy_path) if old_policy_path else None,
              "scope": "服务器项目根 current_disk_bytes; 不含本地镜像，不重复扣 cumulative_written_bytes",
              "capacity_gate": "current_project_root_plus_next_batch_worst_case_temp_peak <= 256 GiB"}
    write_json(OUT / "storage_policy_revision_20261120.json", policy)
    write_json(OUT / "storage_reconciliation.json", {
        "time": NOW, "current_disk_bytes": before["current_disk_bytes"],
        "current_disk_gib": before["current_disk_bytes"] / 1024**3,
        "experiment_root_disk_bytes": before["experiment_root_disk_bytes"],
        "revision_disk_bytes": before["revision_disk_bytes"],
        "peak_retained_bytes": 133.067 * 1024**3, "peak_retained_source": str(REV / "delivery_20261119/DELIVERY.md"),
        "cumulative_written_bytes": None, "cumulative_written_source": "delivery_20261119 明确记录为未单独测量",
        "local_mirror_bytes": None, "local_mirror_source": "本地镜像在本阶段结束后另行统计",
        "filesystem_available_bytes": before["filesystem_available_bytes"], "free_space_reserve_bytes": 30 * 1024**3,
        "old_128_gib_does_not_stop": True,
        "difference_explanation": "du -sb 是当前项目根实际占用；delivery 的 133.067 GiB 是账本保留峰值；累计写入量没有实测；本地镜像不是服务器根占用。四者分开报告。"})
    nav_dir = OUT / "directory"
    write_text(nav_dir / "README.md", f"""# 2026-11-20 目录导航\n\n盘点时间：{NOW}\n服务器：{HOST}\n项目根：{PROJECT}\n\n本次只增加小型导航、索引和审计记录，物理移动 0 项。旧 `revision_20261118/directory`、`final_audit`、正式 raw、旧 controlled 根、恢复失败证据和 delivery 快照均保持原位。\n\n- 正式数据：`{ROOT}`\n- 正式 raw：`{ROOT / 'raw'}`\n- 当前 80 组交付：`{REV / 'delivery_20261119'}`\n- 最新 final audit：`{REV / 'final_audit'}`\n- 旧 pilot：`{ROOT.parent / 'controlled_action_consequence_20261115'}`\n- 恢复失败证据：`{ROOT / 'qa/restoration_in_progress_20261118T1600Z'}`\n- 本次 CPU 诊断：`{OUT}`\n\n本文件不代表数据 gate 通过。\n""")
    write_json(nav_dir / "inventory.json", directory)
    write_json(nav_dir / "path_map.json", {"formal_data": str(ROOT), "formal_raw": str(ROOT / "raw"),
                                             "delivery_20261119": str(REV / "delivery_20261119"),
                                             "final_audit": str(REV / "final_audit"), "old_pilot": str(ROOT.parent / "controlled_action_consequence_20261115"),
                                             "restoration_failure": str(ROOT / "qa/restoration_in_progress_20261118T1600Z"), "cpu_audit": str(OUT)})
    evidence_entries = []
    evidence_specs = [
        ("latest_delivery", REV / "delivery_20261119/DELIVERY.md", "engineering_pass_development_fail", "outputs/libero_spatial_action_consequence_20261116/revision_20261120/directory_first_cpu_20261120/DELIVERY.md"),
        ("collection_identity", REV / "collection_identity.json", "frozen_identity", "outputs/libero_spatial_action_consequence_20261116/revision_20261120/directory_first_cpu_20261120/collection_identity.json"),
        ("final_audit", REV / "final_audit/audit_summary.json", "pass_with_development_gate_fail", "outputs/libero_spatial_action_consequence_20261116/revision_20261120/directory_first_cpu_20261120/audit_summary.json"),
        ("old_pilot_gate", ROOT / "pilot_gate.json", "historical_fail_preserved", "outputs/libero_spatial_action_consequence_20261116/revision_20261120/directory_first_cpu_20261120/pilot_gate.json"),
        ("restoration_failure", ROOT / "qa/restoration_in_progress_20261118T1600Z/RESTORATION_BLOCKED.json", "historical_failure_preserved", "outputs/libero_spatial_action_consequence_20261116/revision_20261120/directory_first_cpu_20261120/RESTORATION_BLOCKED.json"),
        ("cpu_diagnosis", OUT / "cpu_diagnosis_report.md", "complete", "outputs/libero_spatial_action_consequence_20261116/revision_20261120/directory_first_cpu_20261120/cpu_diagnosis_report.md"),
        ("public_dataset_review", OUT / "public_dataset_review.md", "complete_not_direct_replacement", "outputs/libero_spatial_action_consequence_20261116/revision_20261120/directory_first_cpu_20261120/public_dataset_review.md"),
        ("route_decision", OUT / "next_data_route_decision.md", "complete_no_collection_started", "outputs/libero_spatial_action_consequence_20261116/revision_20261120/directory_first_cpu_20261120/next_data_route_decision.md"),
    ]
    for name, path, status, local_path in evidence_specs:
        evidence_entries.append({"name": name, "path": str(path), "status": status,
                                 "sha256": sha256(path) if path.is_file() else None,
                                 "local_mirror_path": local_path})
    write_json(nav_dir / "evidence_index.json", {"time": NOW, "host": HOST, "entries": evidence_entries,
                                                  "raw_data_index": str(REV / "final_audit/indexes/candidates.jsonl"),
                                                  "local_mirror": "本次同步只含小型 JSON/Markdown/索引，不含 raw、HDF5、模型权重或缓存。"})
    write_json(nav_dir / "rollback.json", {"actual_moves": [], "reverse_moves": [], "reason": "只写独立导航与审计文件，未移动、删除、覆盖或重命名任何原有数据。"})
    write_text(nav_dir / "README.local.md", f"""# 本地导航\n\n服务器入口：`{OUT}`\n本地镜像只包含本次小型文档和索引，不含 raw、HDF5、模型权重或缓存。\n""")
    candidates, states, sources, by_candidate = load_data()
    dev_candidates = [x for x in candidates if x["partition"] == "development"]
    dev_states = [x for x in states if x["partition"] == "development"]
    rows = [inspect_candidate(x) for x in dev_candidates]
    details, state_counts = state_audit(rows, dev_states)
    source_counts = Counter(x["source_group"] for x in rows)
    task_summary = {}
    for task in sorted({x["task"] for x in rows}):
        task_rows = [x for x in rows if x["task"] == task]
        task_details = [x for x in details if x["task"] == task]
        task_summary[task] = {"declared_source_groups": len({x["source_group"] for x in task_rows}), "candidates": len(task_rows),
                              "successes": sum(x["final_success"] for x in task_rows), "failures": sum(not x["final_success"] for x in task_rows),
                              "states": len(task_details), "all_success_states": sum(not x["mixed"] and all(x["success_pattern"]) for x in task_details),
                              "all_failure_states": sum(not x["mixed"] and not any(x["success_pattern"]) for x in task_details),
                              "mixed_states": sum(x["mixed"] for x in task_details),
                              "mixed_sources": len({x["source_group"] for x in task_details if x["mixed"]})}
    same_start = {k: len({x[k] for x in rows}) for k in ["start_primary_sha256", "start_wrist_sha256", "start_proprio_sha256", "start_sim_state_sha256"]}
    state_input_checks = {"complete_four_candidate_states": len(dev_states), "all_have_four_raw_rows": all(len([x for x in rows if x["state_id"] == s["state_id"]]) == 4 for s in dev_states),
                          "within_state_start_primary_equal": all(len({x["start_primary_sha256"] for x in rows if x["state_id"] == s["state_id"]}) == 1 for s in dev_states),
                          "within_state_start_wrist_equal": all(len({x["start_wrist_sha256"] for x in rows if x["state_id"] == s["state_id"]}) == 1 for s in dev_states),
                          "within_state_start_proprio_equal": all(len({x["start_proprio_sha256"] for x in rows if x["state_id"] == s["state_id"]}) == 1 for s in dev_states),
                          "within_state_start_sim_state_equal": all(len({x["start_sim_state_sha256"] for x in rows if x["state_id"] == s["state_id"]}) == 1 for s in dev_states),
                          "within_state_action_hashes_unique": all(len({x["action_sha256"] for x in rows if x["state_id"] == s["state_id"]}) == 4 for s in dev_states),
                          "within_state_metadata_identity_consistent": all(x["metadata_candidate_id"] == x["candidate_id"] and x["metadata_state_id"] == x["state_id"] for x in rows)}
    state_table = {"time": NOW, "partition": "development", "fixed_declared_sources": 20, "candidate_count": len(rows),
                   "source_groups": sorted(source_counts), "source_group_candidate_counts": dict(sorted(source_counts.items())),
                   "state_counts": state_counts, "states": details, "input_identity_checks": state_input_checks}
    write_json(OUT / "development_state_table.json", state_table)
    write_json(OUT / "development_task_summary.json", {"time": NOW, "fixed_source_denominator": 20, "by_task": task_summary,
                                                         "source_group_denominator": {g: {"candidates": n, "has_mixed_state": any(x["source_group"] == g and x["mixed"] for x in details)} for g, n in sorted(source_counts.items())}})
    shortcut = action_shortcut(rows)
    shortcut["input_identity_checks"] = state_input_checks
    shortcut["same_action_repeat_noise"] = {"available_in_current_dev": False, "reason": "当前每个状态是四个不同候选；没有同动作重复执行记录，不能从本批估计重复噪声 Q99。"}
    write_json(OUT / "shortcut_audit.json", shortcut)
    labels = label_audit(rows)
    write_json(OUT / "short_term_vs_final_label_audit.json", labels)
    delivery = json.loads((REV / "delivery_20261119/DELIVERY.md").read_text(encoding="utf-8") if False else "{}")
    report = f"""# 当前 80 组数据 CPU 诊断\n\n时间：{NOW}\n\n## 事实\n\n- 固定 development 分母为 20 个来源，实际读取 {len(rows)} 条候选、{len(dev_states)} 个完整四候选状态。\n- development 有 {state_counts['mixed_states']} 个异结果状态、{state_counts['mixed_pairs']} 个异结果无序配对，来源 {len({x['source_group'] for x in details if x['mixed']})} 个；门槛 40/16/8 仍失败。\n- 四候选同一状态的 primary、wrist、proprio、起点 sim_state 均做了逐状态一致性检查；动作哈希逐状态唯一。详见 `development_state_table.json`。\n- 开发区失败/成功为 {sum(not x['final_success'] for x in rows)}/{sum(x['final_success'] for x in rows)}；任务、来源组和 decision_step 分布保留在 `development_task_summary.json` 与 `shortcut_audit.json`。\n\n## 解释边界\n\n- 动作统计可显示标签关联，不能单独说明模型理解了视觉后果；candidate slot、任务和来源组都是可能的捷径。\n- 当前批没有同动作重复执行，因此不能估计“自然重复噪声”基线，也不能声称 t+16 图像差异已经超过该基线。\n- t+16 标签与最终标签有 {labels['short_long_mismatch_count']}/{labels['denominator_candidates']} 条不一致；最终成功覆盖整条分支，不能直接当作 t+16 不可逆失败。\n\n## 决定\n\n当前 development gate 仍 fail，暂不进入后果预测训练或新增采集。保留 LIBERO-Spatial 作为下一条主路线候选，先做分层、独立来源和失败覆盖协议设计。\n"""
    write_text(OUT / "cpu_diagnosis_report.md", report)
    write_json(OUT / "diagnosis_manifest.json", {"time": NOW, "host": HOST, "cpu_only": True, "gpu_started": False,
                                                   "training_started": False, "sampling_started": False, "test_opened": 0,
                                                   "files": {name: evidence(OUT / name) for name in ["development_state_table.json", "development_task_summary.json", "shortcut_audit.json", "short_term_vs_final_label_audit.json", "cpu_diagnosis_report.md"]},
                                                   "source_files": [evidence(REV / "final_audit/candidates.json"), evidence(REV / "final_audit/states.json"), evidence(REV / "collection_identity.json")]})
    public = {"dataset": "Minhao-VWM-metrics/libero-branch-rollouts", "repository_url": "https://github.com/Minhao-VWM-metrics/libero-branch-rollouts", "scope": "CPU metadata/code snapshot only; no NPZ/HDF5/model binary downloaded in this Goal", "reported_structure": {"tasks": 10, "demos": 500, "branch_points": 1500, "rungs_per_branch": 6, "rollouts": 9000, "mixed_branch_points": 818, "demos_with_mixed_outcomes": 492, "success_any": {"success": 3938, "failure": 5062}}, "evidence": ["outputs/identifiability_audit_20261114/REVIEW.md §4", "outputs/public_branch_dataset_review_20261116/review.md", "outputs/public_branch_dataset_review_20261116/upstream/c2_branch_collect.py", "outputs/public_branch_dataset_review_20261116/upstream/rung_survey.json"], "label_warning": "success_final 与 success_any 口径相差 369 条，不能混用。", "not_a_direct_replacement": True}
    write_json(OUT / "public_dataset_inventory.json", public)
    fields = [
        ("same_branch_start_and_history", "partial", "6 rung 共用 checkpoint/history；公开分支文件只有 final_state，缺真实起点 sim_state 复原凭据。"),
        ("sim_state_object_pose_contacts", "partial", "有 final_state/图像，但缺可验证的起点物体位姿、接触和完整控制器内部状态。"),
        ("proprio_and_dual_images", "reusable", "历史双路图像可复用；proprio 需按公开文件逐字段确认，不能假定等价于本协议。"),
        ("native_candidate_actions", "partial", "有 anchor、噪声、冻结维度和跨 demo donor；候选分布不是当前原生四候选协议。"),
        ("fixed_t_plus_16_and_unified_continuation", "missing", "标签是分支点到 demo 结束的 success_any，没有固定 t+16 与统一续策略。"),
        ("independent_source_split", "partial", "有 demo/task 组织，但 492 个含异结果 demo 不能直接等于 492 个独立真实起点来源。"),
        ("replay_and_controller_reset", "risk", "set_state 只恢复 MuJoCo flatten 状态，OSC goal/interpolator 可能残留；需要独立进程、顺序交换验证。"),
        ("mixed_pairs_and_task_coverage", "exploration_only", "可复用作动作—视觉后果探索；不能在缺起点恢复与短期标签时复算主门控。"),
    ]
    write_json(OUT / "public_dataset_field_audit.json", {"time": NOW, "fields": [{"field": a, "status": b, "evidence": c} for a, b, c in fields]})
    write_json(OUT / "public_dataset_protocol_risks.json", {"risks": ["整段 success_any 不能贴到前 16 步", "rung 强度与结果单调形成元数据捷径", "跨 demo donor 可能破坏同状态解释", "控制器状态与恢复顺序未证实", "demo 与 branch point 不能直接当独立来源"], "required_verification_before_direct_use": ["提供 checkpoint 起点 sim_state/物体位姿/接触/proprio/controller state", "补固定 16 步标签与统一续策略", "独立进程和顺序交换整段恢复验证", "按真实起点建立 source-level split", "在同一构造单元格内保留成功/失败对照"]})
    write_json(OUT / "public_dataset_reuse_plan.json", {"direct_replacement": "否", "auxiliary_exploration": "可以", "author_supplement_or_resampling": "主评测需要", "safe_use": ["分析动作候选与短期图像关系", "复用任务/bddl/候选生成代码作为协议参考", "不把公开标签混入当前 80 组主门控"], "cost": "读取元数据和代码为 CPU/小型文件成本；直接复用需要重新生成或补齐字段，可能重新采集，不能按 9000 条 rollout 直接估算。"})
    write_text(OUT / "public_dataset_review.md", """# 公开数据 CPU 可行性审计\n\n审计对象是 `Minhao-VWM-metrics/libero-branch-rollouts`。结论是：**不能直接替代当前 LIBERO-Spatial 主数据**。\n\n它有同一分支点下的 6 个候选，适合帮助研究动作变化和视觉后果；现有公开证据缺真实起点恢复、控制器完整状态、固定 t+16 标签和统一续策略。其结果还带有扰动强度与成功率单调关系，直接拿来做主评测会引入捷径。\n\n因此只把它作为辅助探索或协议参考。若要升格为主数据，必须先补起点/控制器字段，完成独立进程与顺序交换恢复审计，重定义短期与长期标签，并按真实来源重做独立划分。\n\n证据入口见 `public_dataset_inventory.json` 和本地已保存的公开代码/元数据快照；本 Goal 未下载公开二进制。\n""")
    write_text(OUT / "next_data_route_decision.md", """# 下一条数据路线决策\n\n## 推荐\n\n**保留当前 LIBERO-Spatial，按任务、来源和决策时刻做新的独立扩展设计；本文件只做决策，不启动采集。** 当前 80 组工程完整性通过，development 门控仍失败，最直接的证据缺口是异结果来源和任务覆盖不足。\n\n## 三条路线\n\n|路线|证据|成本与风险|决定|\n|---|---|---|---|\n|LIBERO-Spatial 分层扩展|字段、恢复、原生四候选和发布链已核验；开发区 20 来源仅 7 异结果状态、5 来源|需要新 execution、失败覆盖设计和约 2× 临时空间；不能按旧比例盲采|推荐|\n|公开 branch-rollouts|同一分支点有 6 候选、可做动作—视觉探索|起点恢复、控制器、固定 t+16、统一续策略缺失，存在强度捷径；不能直接替代|保留为辅助|\n|更换 benchmark|当前问题是覆盖和协议，不是 benchmark 难度；换 benchmark 会丢失现有恢复与字段资产|重建安装、协议、恢复和存储账本，若全成功/全失败研究价值更低|暂不采用|\n\n## 开始新采集前的门控\n\n1. 写独立 protocol/execution，预声明任务、来源、决策时刻、候选和失败覆盖目标。\n2. 保留 20 个 development 来源分母，目标至少 40 个异结果状态、16 个异结果来源、8 个任务各有异结果来源。\n3. 先 CPU dry-run 检查只选 60 个剩余来源/新来源，不混入 420 个 unassigned，不解封 formal test。\n4. 建立同动作重复噪声与 t+16 标签检查；仅在目录、容量和恢复 gate 通过后讨论 GPU。\n5. 存储按 256 GiB 项目保留上限、30 GiB 文件系统余量、当前占用与最坏临时峰值核对；累计写入量单独记录。\n\n## 需要用户决定\n\n是否授权下一轮受限 LIBERO-Spatial 分层扩展，以及是否接受新的失败覆盖/候选协议。没有这个决定前，不启动 GPU、训练、采样、公开数据下载或 benchmark 切换。\n""")
    evidence_entries = []
    evidence_specs = [
        ("latest_delivery", REV / "delivery_20261119/DELIVERY.md", "engineering_pass_development_fail"),
        ("collection_identity", REV / "collection_identity.json", "frozen_identity"),
        ("final_audit", REV / "final_audit/audit_summary.json", "pass_with_development_gate_fail"),
        ("old_pilot_gate", ROOT / "pilot_gate.json", "historical_fail_preserved"),
        ("restoration_failure", ROOT / "qa/restoration_in_progress_20261118T1600Z/RESTORATION_BLOCKED.json", "historical_failure_preserved"),
        ("cpu_diagnosis", OUT / "cpu_diagnosis_report.md", "complete"),
        ("public_dataset_review", OUT / "public_dataset_review.md", "complete_not_direct_replacement"),
        ("route_decision", OUT / "next_data_route_decision.md", "complete_no_collection_started"),
    ]
    for name, path, status in evidence_specs:
        evidence_entries.append({"name": name, "path": str(path), "status": status,
                                 "sha256": sha256(path) if path.is_file() else None,
                                 "local_mirror_path": "outputs/libero_spatial_action_consequence_20261116/revision_20261120/" + OUT.name + "/" + path.name})
    write_json(OUT / "directory/evidence_index.json", {"time": NOW, "host": HOST, "entries": evidence_entries,
                                                       "raw_data_index": str(REV / "final_audit/indexes/candidates.jsonl"),
                                                       "local_mirror": "本次同步只含小型 JSON/Markdown/索引，不含 raw、HDF5、模型权重或缓存。"})
    after = storage_snapshot("after_cpu_outputs")
    write_json(OUT / "storage_snapshot_after.json", after)
    mirror_meta = {"server_output": str(OUT), "time": datetime.now(timezone.utc).isoformat(), "local_mirror_pending": False,
                   "local_mirror_verification": "由本地 sync_verification.json 在服务器输出同步后完成；服务器本身不保存本地镜像副本。",
                   "server_growth_bytes": after["current_disk_bytes"] - before["current_disk_bytes"], "physical_moves": 0}
    write_json(OUT / "run_summary.json", mirror_meta)
    print(json.dumps({"output": str(OUT), "development": state_counts, "physical_moves": 0, "server_growth_bytes": mirror_meta["server_growth_bytes"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
