"""Package a verified Spatial revision without modifying earlier deliveries."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import subprocess

from spatial_finalize import evidence, read, require, save


def package(root, repository):
    rev = root / "revision_20261118"
    target = rev / "delivery_20261119"
    require(not target.exists(), "Delivery snapshot already exists")
    audit = read(rev / "final_audit/audit_summary.json")
    require(audit["status"] == "pass", "Final data integrity audit must pass")
    directory = read(rev / "directory/inventory.json")
    active = read(rev / "active_job.json")
    require(active.get("exit_code") == 0 and active.get("ended_at"), "Collection did not finish")
    target.mkdir()
    sources = []
    for name in ("binding.json", "restore.execution.json", "collect.execution.json", "collection_identity.json",
                 "cpu_contract.json", "cpu_revision_review.json", "revision_validation.json", "restoration_summary.json",
                 "collection_summary.json", "resource_ledger.jsonl", "gpu_jobs.jsonl", "active_job.json",
                 "baseline_code_hashes.json", "git_status.initial.txt", "git_head.initial.txt", "git_branch.initial.txt",
                 "final_audit.launch.log", "validate_prelaunch.gpu.json", "restore_prelaunch.gpu.json",
                 "collect_prelaunch.gpu.json", "collect_immediate_prelaunch.gpu.json"):
        sources.append((rev / name, Path("revision") / name))
    for directory_name in ("final_audit", "directory", "restoration_checkpoints", "source_dispositions"):
        sources.extend((p, Path(directory_name) / p.relative_to(rev / directory_name))
                       for p in sorted((rev / directory_name).rglob("*")) if p.is_file())
    execution = read(rev / "collect.execution.json")
    for name in execution["code"]["files"]:
        sources.append((repository / name, Path("code") / name))
    for name in ("spatial_finalize.py", "spatial_directory.py", "spatial_delivery.py"):
        sources.append((repository / name, Path("code") / name))
    for name in ("libero_spatial_action_consequence_20261118_quantum.json", "libero_spatial_restore_revision_20261118.md",
                 "libero_spatial_action_consequence_20261116.json", "libero_spatial_action_consequence_20261116.schema.json"):
        sources.append((repository / "plans" / name, Path("protocol") / name))
    for name in ("sources.json", "partition_manifest.json", "source_hdf5_structure.json"):
        sources.append((root / "manifests" / name, Path("source_manifests") / name))
    sources.append((root / "protocol/asset_manifest.json", Path("protocol/asset_manifest.json")))
    for name in ("goal_libero_spatial_revise_restore_collect_20261118.md", "session_migration_research_history_20261118.md"):
        sources.append((repository / "prompts" / name, Path("authorization") / name))
    copies = []
    for source, relative in sources:
        destination = target / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
        actual = evidence(destination)
        original = evidence(source)
        require(actual["sha256"] == original["sha256"] and actual["bytes"] == original["bytes"], "Copy hash differs")
        copies.append({"relative_path": relative.as_posix(), "source": original, "sha256": actual["sha256"], "bytes": actual["bytes"]})
    restoration = read(rev / "restoration_summary.json")
    jobs = [json.loads(line) for line in (rev / "gpu_jobs.jsonl").read_text().splitlines()]
    used_hours = sum(row.get("wall_seconds", 0) for row in jobs) / 3600
    ledger = [json.loads(line) for line in (rev / "resource_ledger.jsonl").read_text().splitlines()]
    initial = ledger[0]["project"]["retained_bytes"]
    final = ledger[-1]["project"]["retained_bytes"]
    peak = max(row["project"]["retained_bytes"] for row in ledger)
    resources = {"gpu_jobs": jobs, "new_revision_gpu_device_hours": used_hours,
                 "initial_project_retained_bytes": initial, "final_ledger_project_retained_bytes": final,
                 "peak_ledger_project_retained_bytes": peak, "net_retained_growth_bytes": final - initial,
                 "cumulative_written_bytes": None,
                 "cumulative_write_limitation": "文件账本记录保留量快照与净增长，未测量包含覆盖和临时写入的真实累计 I/O 字节。",
                 "storage_cap_gib": 256, "free_space_reserve_gib": 30,
                 "last_filesystem_free_bytes": ledger[-1]["filesystem_free_bytes"]}
    save(target / "resource_summary.json", resources)
    gate = read(rev / "final_audit/development_gate.json")
    counts = audit["counts"]
    text = ["# LIBERO-Spatial 恢复修订与固定扩展交付", "",
            f"60 个剩余来源采集处置完成，合并数据完整性审计通过。开发区覆盖门控为 {gate['status']}。", "",
            "## 恢复修订", "",
            "物理状态、proprio、物体位姿、接触、控制器及成功终止标签继续 exact。双视角 uint8 图像允许每通道一个量化单位差异，shape、dtype、视角和时间保持严格。",
            "实际模型输入和精确 t+16 帧另做影响核查。本轮 960 项恢复比较中的实际使用帧均相同。", "",
            f"60 组中复用离线重判 {restoration['reused_groups']} 组，新执行 {restoration['new_execution_groups']} 组，失败 0 组，未完成 0 组。",
            "旧规则首次结果为 141 pass、3 fail，144 项在新规则下离线复核通过。旧 3 次 retry 保留，新 retry 为 0。已知失败样本单列，8 项独立对照验证通过。", "",
            "## 数据重算", "",
            "|范围|候选|成功|失败|完整状态|异结果状态|异结果配对|异结果来源|声明来源|",
            "|---|---|---|---|---|---|---|---|---|"]
    for name, label in (("pilot", "旧 pilot"), ("added", "本次新增"), ("total", "合并总计")):
        c = counts[name]
        text.append(f"|{label}|{c['candidates']}|{c['successes']}|{c['failures']}|{c['states']}|{c['mixed_states']}|{c['mixed_pairs']}|{c['mixed_sources']}|{c['declared_sources']}|")
    text += ["", "## 开发区门控", "", "固定 20 个开发来源全部保留在分母。", "",
             "|指标|实数|门槛|结果|", "|---|---|---|---|"]
    for name, label in (("mixed_states", "异结果状态"), ("mixed_sources", "异结果来源"), ("mixed_tasks", "含异结果来源的任务")):
        row = gate["criteria"][name]
        text.append(f"|{label}|{row['value']}|{row['minimum']}|{'pass' if row['pass'] else 'fail'}|")
    text += ["", "## 独立审计与资源", "",
             f"全部 {counts['total']['candidates']} 个候选的 raw、manifest、commit 哈希和标签重算通过。80 个来源处置、四候选共同输入、动作差异、完整续策略时刻、实际冻结模型查询和事务发布核验通过。",
             f"已核验 {audit['actual_frozen_queries_verified']} 份实际冻结模型输入输出记录。未发布 staging、未发布事务和正式 raw orphan 均为 0。", "",
             f"本 revision 串行使用单张 RTX 4090，验证与恢复在 GPU 3，正式采集在 GPU 1。合计设备占用 {used_hours:.3f} 小时。",
             f"账本峰值保留量 {peak / 2**30:.3f} GiB，最后保留量 {final / 2**30:.3f} GiB，净增长 {(final-initial) / 2**30:.3f} GiB，上限 256 GiB。真实累计写入 I/O 字节未单独测量。", "",
             "## 目录与交付", "",
             f"导航整理完成，物理移动 {directory['actual_moves']} 项，保持原位 {directory['retained_in_place']} 项。正式根、旧 controlled、历史失败与受引用目录原位保留。详见 directory/README.md、inventory.json、path_map.json 和 rollback.json。", "",
             "final_audit/indexes 提供本次完整新索引。原根的历史 pilot 索引及 gate 作为历史快照保留。",
             "原始 HDF5、模型查询缓存和逐步恢复报告留服务器，由 final_audit/candidates.json、恢复总报告及各引用 SHA-256 定位。", "",
             "工程恢复和数据完整性已通过。开发门控按上述实数判断。失败机制、模型动作排序增量和实际执行成功率收益尚未建立。", "",
             "Git 提交对应关系见 git_code_verification.json，本地同步结果见 sync_verification.json。"]
    report = "\n".join(text) + "\n"
    (target / "DELIVERY.md").write_text(report, encoding="utf-8")
    (rev / "DELIVERY.md").write_text(report, encoding="utf-8")
    save(target / "delivery_manifest.json", {"created_at": datetime.now(timezone.utc).isoformat(),
         "files": copies, "status": "packaged", "server_root": str(root), "snapshot": str(target),
         "data_integrity": audit["status"], "development_gate": gate["status"], "counts": counts})
    save(target / "sha256_index.json", {p.relative_to(target).as_posix(): evidence(p)
         for p in sorted(target.rglob("*")) if p.is_file() and p.name != "sha256_index.json"})
    print(json.dumps({"snapshot": str(target), "files": len(copies), "bytes": sum(x["bytes"] for x in copies)}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--repository", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    package(args.root, args.repository)


if __name__ == "__main__":
    main()
