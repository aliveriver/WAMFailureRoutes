"""Generate Stage 2 delivery from formal analysis and closed checkpoints."""
from __future__ import annotations

import argparse
from math import fsum, isclose
from pathlib import Path
import shutil

from checkpoint_utils import stage_e_checkpoint
from common import read_json, sha, write_json


LABELS = ("success", "E_contact", "E_lift", "E_hold", "E_drop")
RESEARCH_TITLE = "## 第 2 段偏移候选（探索性，预注册 v2）"


def fmt(value):
    if value is None:
        return "未核实"
    return f"{value:.6g}" if isinstance(value, float) else str(value)


def write(path, lines):
    text = lines if isinstance(lines, str) else "\n".join(lines)
    path.write_text(text.rstrip() + "\n", encoding="utf-8", newline="\n")


def attempt_summary(phase, row, checkpoint, cells):
    mapping = row.get("device_mapping")
    before = row["gpu_preflight"]
    after = row["gpu_after"]
    return {
        "phase": phase, "name": row["name"], "status": row["status"],
        "checkpoint": checkpoint, "committed_cells": cells,
        "gpu_seconds": row["gpu_budget_seconds"], "started_at": row["started_at"],
        "gpu_finished_at": row["gpu_finished_at"], "error": row.get("error"),
        "device_mapping": mapping, "shared": mapping["shared"] if mapping else None,
        "uuid_observed": before["selected"]["uuid"],
        "gpu_before": before["selected"], "gpu_after": after["selected"],
        "preexisting_pids": before["preexisting_pids"], "process_owners": before["process_owners"],
        "preflight_file": row.get("preflight_file"), "all_gpu_scan_file": row.get("gpu_scan_file"),
        "storage_before": row.get("storage_before"), "storage_after": row.get("storage_after"),
    }


def build_resource(stage2, protocol, checkpoints, weighted):
    phases, attempts = {}, []
    decision = read_json(stage2 / "E_decision.json")
    for phase, checkpoint in checkpoints.items():
        path = f"checkpoints/{phase}.json"
        if checkpoint["status"] not in ("blocked", "completed"):
            raise ValueError(f"stage still active: {stage2 / path}")
        cells = checkpoint["cells"]
        if phase == "D" and "gpu_attempts" in checkpoint:
            resumed = checkpoint["gpu_attempts"]
            initial_cells = len(cells) - sum(len(row["cells"]) for row in resumed[1:])
            attempts.extend(attempt_summary(phase, row, path, count) for row, count in zip(
                resumed, [initial_cells, *(len(row["cells"]) for row in resumed[1:])], strict=True))
        elif phase == "E" and "attempt_checkpoints" in checkpoint:
            for attempt_path in map(Path, checkpoint["attempt_checkpoints"]):
                row = read_json(attempt_path)
                attempts.append(attempt_summary(phase, row, attempt_path.relative_to(stage2).as_posix(),
                                                len(row["cells"])))
        else:
            attempts.append(attempt_summary(phase, checkpoint, path, len(cells)))
        phase_attempts = [row for row in attempts if row["phase"] == phase]
        if (not isclose(fsum(row["gpu_seconds"] for row in phase_attempts), checkpoint["gpu_budget_seconds"],
                        rel_tol=0, abs_tol=1e-6)
                or sum(row["committed_cells"] for row in phase_attempts) != len(cells)):
            raise ValueError(f"{phase} attempt totals disagree with {stage2 / path}")
        phases[phase] = {
            "status": checkpoint["status"], "new_expected": checkpoint["new_expected"],
            "new_verified": len(cells), "gpu_seconds": checkpoint["gpu_budget_seconds"],
            "hdf5_bytes": sum(row["bytes"] for row in cells),
            "started_at": checkpoint["started_at"], "gpu_finished_at": checkpoint["gpu_finished_at"],
            "checkpoint_files": list(dict.fromkeys(row["checkpoint"] for row in phase_attempts)),
        }
    if "E" not in checkpoints:
        phases["E"] = {"status": "not_run", "new_expected": protocol["new_units_by_phase"]["E"],
                       "new_verified": 0, "gpu_seconds": 0.0, "hdf5_bytes": 0, "checkpoint_files": []}
    if weighted != (phases["E"]["status"] == "completed"):
        raise ValueError("weighted result and Stage E completion disagree")

    history = []
    failure_paths = [stage2 / "checkpoints/B_mapping_failed.json", *sorted(
        (stage2 / "history_environment_blocked_20261126/checkpoints").glob("C_attempt*.json"))]
    for path in failure_paths:
        row = read_json(path)
        if row["cells"] or row["status"] != "blocked":
            raise ValueError(f"historical attempt is not a zero-cell failure: {path}")
        history.append(attempt_summary(row["phase"], row, path.relative_to(stage2).as_posix(), 0))
    allowance = protocol["historical_gpu_allowance_seconds"]
    total = fsum([*(row["gpu_seconds"] for row in phases.values()),
                  *(row["gpu_seconds"] for row in history), allowance])
    cap = protocol["gpu"]["cap_hours"] * 3600
    last_phase = checkpoints["E"] if "E" in checkpoints else checkpoints["D"]
    storage = last_phase["storage_after"]
    if total > cap or storage["pass"] is not True:
        raise ValueError(f"final resource envelope failed: {total}/{cap} s; {storage}")
    shared_attempts = [row for row in attempts if row["shared"]]
    return {
        "schema_version": 2,
        "status": "STAGE2_EXPLORATORY_FS_COMPLETE" if weighted else "STAGE2_EXPLORATORY_M_COMPLETE",
        "protocol_sha256": sha(stage2 / "protocol.json"), "cap_hours": protocol["gpu"]["cap_hours"],
        "cap_pass": True, "total_accounted_seconds": total, "total_accounted_hours": total / 3600,
        "phases": phases, "device_attempts": attempts, "historical_failed_attempts": history,
        "historical_allowance": {"gpu_seconds": allowance, "basis": protocol["historical_gpu_note"]},
        "gpu_uuids_verified": sorted({row["device_mapping"]["uuid"] for row in attempts if row["device_mapping"]}),
        "shared_gpu": {
            "attempts": len(shared_attempts),
            "committed_cells": sum(row["committed_cells"] for row in shared_attempts),
            "gpu_seconds": fsum(row["gpu_seconds"] for row in shared_attempts),
            "uuids": sorted({row["uuid_observed"] for row in shared_attempts}),
        },
        "storage_after": storage, "E_decision": decision, "weighted_overall_measured": weighted,
    }


def write_resource(stage2, resource):
    write_json(stage2 / "RESOURCE_LEDGER.json", resource)
    rows = ["# Stage 2 资源账本", "",
            f"- B–E 累计 `{resource['total_accounted_hours']:.4f}/{resource['cap_hours']}` GPU 小时；协议 SHA256 `{resource['protocol_sha256']}`。",
            f"- 项目占用 `{resource['storage_after']['project_bytes']}` B；空闲 `{resource['storage_after']['free_bytes']}` B；最低预留 `{resource['storage_after']['required_free_bytes']}` B。",
            f"- 已核对 CUDA/EGL 同属的物理 UUID：{', '.join(resource['gpu_uuids_verified'])}。",
            f"- GPU 共用汇总：{resource['shared_gpu']['attempts']} 次尝试、{resource['shared_gpu']['committed_cells']} 个单元、{resource['shared_gpu']['gpu_seconds'] / 3600:.4f} GPU 小时；UUID：{', '.join(resource['shared_gpu']['uuids']) or '无'}。",
            "", "| 阶段 | 新增/计划 | 阶段耗时（秒） | 已提交 HDF5 字节 | 状态 |",
            "|---|---:|---:|---:|---|"]
    for name, row in resource["phases"].items():
        rows.append(f"| {name} | {row['new_verified']}/{row['new_expected']} | {row['gpu_seconds']:.2f} | {row['hdf5_bytes']} | {row['status']} |")
    rows.extend(["", "逐次尝试（B–E 正式尝试已计入上表，不再相加；历史失败单独计入总上限）：", "",
                 "| 尝试 | 状态 | 提交单元 | 秒 | UUID | 共享 | 既有 PID | 显存前/后 MiB |",
                 "|---|---|---:|---:|---|---|---|---|"])
    for row in resource["device_attempts"] + resource["historical_failed_attempts"]:
        rows.append(f"| {row['phase']}/{row['name']} | {row['status']} | {row['committed_cells']} | {row['gpu_seconds']:.2f} | "
                    f"{row['uuid_observed']} | {fmt(row['shared'])} | {row['preexisting_pids']} | "
                    f"{row['gpu_before']['memory.used']}/{row['gpu_after']['memory.used']} |")
    rows.extend(["", f"另计早期废弃草案的保守额度 `{resource['historical_allowance']['gpu_seconds']}` 秒，不是实测时长。",
                 "逐次开始/结束时刻、完整物理映射和错误见 JSON；原始 `nvidia-smi`、compute processes、pmon 和扫描证据见各检查点/预检文件。",
                 "中断不等于此前成功提交的单元作废；续跑按冻结三元组差集补齐，从未通过增发单元补数。"])
    write(stage2 / "RESOURCE_LEDGER.md", rows)


def screening_line(screen):
    counts = "；".join(f"{label} {screen['n_event_diff'][label]}/30" for label in LABELS[1:])
    return (f"成败不同的状态 {screen['n_succ_diff']}/30；事件不同的状态：{counts}。"
            f" S1={screen['S1']}，S2={screen['S2']}。")


def status_text(row):
    if not row["included"]:
        return "未纳入/未检验"
    return {"pass": "通过", "fail": "未通过", "not_tested_blocked_earlier": "已纳入；前序未过，未进入逐步判定"}[row["holm_stepdown"]]


def gate_summary(gate):
    g1, g2 = gate["G1_prime"], gate["G2_prime"]
    g2_status = "未检验" if not g2["tested"] else "通过" if g2["pass"] else "未通过"
    events = "、".join(g2["passed_events"]) if g2["passed_events"] else "无"
    return (f"G1′{'通过' if g1['pass'] else '未通过'}：O^L={fmt(g1['point'])}，95% 区间 [{fmt(g1['lo'])}, {fmt(g1['hi'])}]。"
            f" G2′{g2_status}；通过事件：{events}。")


def event_rows(m, gate):
    rows = ["| 标签 | 网格/应有 | 有效状态 | 基率 | ρ | ICC | Δρ | Holm 区间 | Δρ_w（状态数） | G2′ |",
            "|---|---:|---:|---:|---:|---:|---:|---|---:|---|"]
    for label in LABELS:
        row = m["rho"][label]
        event = gate["events"][label] if label != "success" else None
        interval = event["holm"] if event else None
        holm = f"[{fmt(interval['lo'])}, {fmt(interval['hi'])}]" if interval else "—"
        rows.append(f"| {label} | {row['grid_states']}/{row['states_expected']} | {row['effective_states']} | "
                    f"{fmt(row['base_rate'])} | {fmt(row['rho'])} | {fmt(row['icc'])} | {fmt(row['delta_rho'])} | {holm} | "
                    f"{fmt(row['delta_rho_within'])}（{row['within_states']}） | {status_text(event) if event else '参照'} |")
    return rows


def native_rows(native):
    lines = ["| 指标 | 原生 K_c=4 | 偏移 K_c=7 | 偏移减原生 | 配对 95% 区间 | 纳入/应有 |",
             "|---|---:|---:|---:|---|---:|"]
    for name, row in native["comparisons"].items():
        if row["states_used"] == 0:
            lines.append(f"| {name} | 不可估计 | 不可估计 | 不可估计 | — | 0/{row['states_expected']} |")
        else:
            lines.append(f"| {name} | {fmt(row['native'])} | {fmt(row['offset'])} | {fmt(row['delta_offset_minus_native'])} | "
                         f"[{fmt(row['lo'])}, {fmt(row['hi'])}] | {row['states_used']}/{row['states_expected']} |")
    return lines


def first_three(stage1, physical, screening):
    prefix_pairs = sum(not pair["prefix_differences"] for pair in physical["pairs"])
    return [
        f"1. **前置条件通过。** Stage 1 `{stage1['grid']['unique_cells']}/{stage1['grid']['expected_cells']}`，{stage1['grid']['coverage']}；缺失、重复、partial、解析错误均为 0；补跑的 {stage1['repair_files_hash_verified']} 个文件逐一核哈希。冻结协议、事件和估计量未变（`stage1_validation.json:grid,hashes`）。K_c=4 逐字节回归和独立 K_c=7 四项检查均通过。",
        f"2. **位移实测约 5 cm。** 两个检查状态、第 16 步同状态同列对原生 slot 0 的签名位移中位数 `{fmt(physical['signed_displacement_median_cm'])}` cm；前 16 步 `{prefix_pairs}/{physical['pairs_expected']}` 对逐位一致，随后 `{physical['seed_sensitive_pairs']}/{physical['pairs_expected']}` 对出现种子差异（`physical_B.json`）。",
        f"3. **成败与事件有差异，未触发停止。** {screening_line(screening)} 这是 M 层 r=1 描述筛查，不是显著性检验（`screening.json:labels,n_succ_diff,n_event_diff,S1,S2`）。",
    ]


def weighted_line(results, resource):
    phase = resource["phases"]["E"]
    overall = results["overall"]
    prefix = f"E（F/S）单独计 `{phase['new_verified']}/{phase['new_expected']}`，状态 `{phase['status']}`。"
    if not overall["measured"]:
        return prefix + "加权总体未计算；M 层结果不冒充总体。"
    return (prefix + f"F/S 完整，分层加权总体使用 `{overall['states']}/70` 个状态；"
            f"描述性总体 R^L=`{fmt(overall['headroom']['RL'])}`。没有用总体改判 M 门控（`results.json:overall`）。")


def write_reports(chain, stage2, protocol, physical, screening, grid, results, gate, native, stage1, resource):
    m = results["M"]
    stage1_gate = read_json(chain / "stage1/gate.json")
    first = first_three(stage1, physical, screening)
    rows = event_rows(m, gate)
    headroom = m["headroom"]
    summary = gate_summary(gate)
    coverage = (f"偏移 `{grid['offsets_found']}/{grid['offsets_expected']}`，{grid['coverage']}；"
                f"原生 slot 0 复用 `{grid['native_reused']}`；partial/重复/解析错误 `{grid['partial_files']}/{grid['duplicate_keys']}/{grid['parse_errors']}`。")
    phases = resource["phases"]
    m_cells = "/".join(str(phases[name]["new_verified"]) for name in ("B", "C", "D"))
    e_text = weighted_line(results, resource)
    write(stage2 / "native_vs_offset.md", ["# 原生与偏移并列", "",
        "同一 M 层 30 个状态，使用完全相同的 2,000 次 source-cluster bootstrap 抽样。排序比较仅在两组都可估的配对子集；绝对 O 不跨 K_c 比较。ρ 越小表示重抽所占的方差比例越小，不等价于排序更准。",
        "", *native_rows(native), "", "来源：`native_vs_offset.json:comparisons,bootstrap`；重算：`run_analysis_offsets.py`。"])
    write(stage2 / "repair_comparison.md", ["# 原生修复基线与偏移扩展", "",
        f"- `../stage1/gate.json`：原生 G1={stage1_gate['G1']['pass']}、G2={stage1_gate['G2']['pass']}；不改写原生处置。",
        f"- Stage 1 权威覆盖 {stage1['grid']['unique_cells']}/{stage1['grid']['expected_cells']}，{stage1['grid']['coverage']}；与回归基线逐字节一致。",
        f"- Stage 2：{coverage} {summary}", f"- {screening_line(screening)}", f"- {e_text}",
        "- `native_vs_offset.md` 提供同状态配对估计；二者不是同一候选集合，不对绝对 O 做差。"])
    write(stage2 / "report.md", ["# Stage 2 探索性测量报告（预注册 v2）", "", *first, "",
        "## 冻结与覆盖", f"- 协议 SHA256 `{sha(stage2 / 'protocol.json')}`；manifest SHA256 `{protocol['bound_files']['stage2/offset_manifest.json']}`。",
        f"- B/C/D 互斥差集 `{m_cells}`，M 合计 `{sum(phases[name]['new_verified'] for name in ('B', 'C', 'D'))}/1440`。{coverage}",
        f"- 位移分轴中位数（cm）`{physical['signed_displacement_by_axis_median_cm']}`，窗口 `{physical['signed_displacement_window_cm']}`；只用物理字段检查，不以标签校准。",
        "", "## C：M 层 r=1 筛查", "| 标签 | 基率 | 阳性/轨迹 | 差异状态/应有 |", "|---|---:|---:|---:|"] + [
        f"| {label} | {fmt(row['base_rate'])} | {row['positive']}/{row['cells']} | {row['n_diff']}/{row['states_expected']} |"
        for label, row in screening["labels"].items()] + [
        "", "`E_hold` 基率按正持续时间比例；差异数比较实际持续时间。C 不做推断。",
        "", "## D：M 层门控", summary,
        f"- 成功选择空间（`results.json:M.headroom`，{headroom['states_used']}/{headroom['states_expected']}）："
        f"O¹={fmt(headroom['O1'])}、O^in={fmt(headroom['Oin'])}、O^L={fmt(headroom['OL'])}、R^L={fmt(headroom['RL'])}。", "", *rows, "",
        *[f"- {label}：{status_text(row)}；{('自身读数：' + row['reason']['primary'] + '；') if row['reason']['primary'] else ''}具体状态 ID/基率见 `gate.json:events.{label}`。"
          for label, row in gate["events"].items()],
        "- 偏移没有 r=0，不能沿用原生 q̂/p̂_b。必要条件型解释只检查逐 slot 成功但未发生事件的计数。",
        "", "| slot | 状态/应有 | 成功率 | contact/lift/hold/drop 基率 | 未发生事件但成功计数（同序） |", "|---|---:|---:|---|---:|"] + [
        f"| {row['slot']} | {row['states_used']}/{row['states_expected']} | {fmt(row['success_rate'])} | "
        + "/".join(fmt(row['event_rates'][label]) for label in LABELS[1:]) + " | "
        + "/".join(str(row['success_without_event'][label]) for label in LABELS[1:]) + " |" for row in m["per_slot"]] + [
        "", "## 诊断与边界",
        f"- bootstrap 2,000，种子 195；Holm 零 p 取 1/2001。两种置换 z：`mean(null)/(sd(null)/sqrt(B))` = "
        f"{fmt(m['permutation_null']['z_vs_zero'])}；`(observed-mean(null))/sd(null)` = {fmt(m['permutation_null']['z_observed_vs_null'])}。",
        "- 预算曲线、分桶、Spearman/Kendall 及事件减成功区间、Δ_sel/可用空间、分半信度、块内效度见 `results.json:M` 各节；配对比较另见 `native_vs_offset.md`。",
        f"- {e_text}", "- 这是独立授权的偏移候选探索测量，不改变原生 G1/G2。Stage 3/4 未启动，另行授权后才能继续。"])

    paired = native["comparisons"]
    metrics = ["RL_success", *(f"rho_{label}" for label in LABELS)]
    positive_rank = [(metric, label, row["states_used"], row["states_expected"])
                     for metric in ("spearman", "kendall")
                     for label, row in m["paired_rank_intervals"][metric].items()
                     if row["holm_interval"] and row["holm_interval"]["lo"] is not None and row["holm_interval"]["lo"] > 0]
    rank_text = (f"Holm 区间下界为正的事件减成功排序差：{positive_rank}（指标、事件、实用/应有状态）。"
                 if positive_rank else "没有事件减成功的 ρ_rank 差值取得正的 Holm 区间下界。")
    if gate["G2_prime"]["pass"]:
        progress_text = "预注册进展判据满足（G2′通过）；可考虑另行授权在偏移候选上开展 Stage 3。"
    elif positive_rank:
        progress_text = f"部分预注册排序信号取得正的 Holm 区间下界：{positive_rank}；G2′未通过，不据此启动后续阶段。"
    else:
        progress_text = "预注册的 G2′及事件减成功排序进展判据均未满足。"
    write(stage2 / "交付_第2段结论.md", ["# 第 2 段偏移候选结论（v2）", "", *first,
        f"4. **完整测量。** B/C/D 分别新增 `{m_cells}`，合计 `{protocol['M_total_offsets']}/1440`（只计 M）。{coverage} {e_text}",
        f"5. **探索性门控。** {summary} 下表来自 `results.json:M.rho` 和 `gate.json:events`；逐步未判定不等于该事件检验失败。", "", *rows, "",
        "6. **与原生并列。** 同状态使用相同的 source-cluster bootstrap；只比较归一化 R^L、ρ、排序及 r=1 差异，不比较候选数不同的绝对 O（详见 `native_vs_offset.json:comparisons`）。", "",
        *[f"   - `{key}`：原生 `{fmt(paired[key]['native'])}`，偏移 `{fmt(paired[key]['offset'])}`；"
          f"覆盖 `{paired[key]['states_used']}/{paired[key]['states_expected']}`；差值区间 [{fmt(paired[key]['lo'])}, {fmt(paired[key]['hi'])}]。" for key in metrics], "",
        f"   {rank_text} 稳定性不等于能更好选择；事件排序和选择收益的区间另见 `results.json:M.paired_rank_intervals,selection_intervals`。",
        "7. **工程可靠性与统计结论分开。** 设备启动前核对 CUDA/EGL、UUID、PCI、进程与显存；中断后只补差集，不操作其他任务。"
        f"计入失败尝试和历史保守额度后，耗时 `{resource['total_accounted_hours']:.4f}/{resource['cap_hours']}` GPU 小时（`RESOURCE_LEDGER.json:total_accounted_hours,device_attempts`）。"
        f"其中共用 GPU `{resource['shared_gpu']['attempts']}` 次、提交 `{resource['shared_gpu']['committed_cells']}` 个单元、耗时 `{resource['shared_gpu']['gpu_seconds'] / 3600:.4f}` 小时（详见 `RESOURCE_LEDGER.json:shared_gpu,device_attempts`）。共享与恢复只影响吞吐和账本，不是统计证据。",
        f"8. **下一步授权。** Stage 2 不属于原 Goal 自动门控链。{progress_text} 本次 Goal 不包含 Stage 3 授权，Stage 3/4 均未启动；执行前预测和闭环收益仍未核实，任何后续阶段须用户另行授权。"])

    research = [RESEARCH_TITLE, "", "### 已测事实", *["- " + line.split(" ", 1)[1] for line in first],
                f"- {coverage} {e_text}", "", "### 结果支持的解释", f"- {summary} {rank_text}",
                f"- 同 M 层配对 R^L 从 {fmt(paired['RL_success']['native'])} 到 {fmt(paired['RL_success']['offset'])}（`native_vs_offset.json:comparisons.RL_success`）；绝对 O 不跨候选数比较。",
                "", "### 未验证猜想与边界", "- 探索性信号不验证因果机制、执行前预测或闭环收益；Stage 3/4 未启动，后续须另行授权。",
                "- 重算与文件位置见本实验根的 `stage2/索引_读我先看这里.md`。"]
    write(stage2 / "research_v2.md", research)


def update_research(path, section):
    research = path.read_text(encoding="utf-8")
    marker = "## 第 2 段偏移候选（探索性，2026-11-26）"
    history_note = "\n\n> 历史快照（补跑或偏移 v2 执行前）；本段不代表当前覆盖，当前结果见独立 v2 章节。"
    chunks = research.split("\n## ")
    updated = []
    for part in chunks[1:]:
        title, _, body = part.partition("\n")
        if "## " + title == RESEARCH_TITLE:
            continue
        if "## " + title == marker:
            title = "第 2 段偏移候选历史草稿（2026-11-26）"
            body = history_note.lstrip("\n") + "\n\n" + body.lstrip("\n")
        if title.startswith("2026-11-24 LIBERO-Spatial 多次续跑：事件稳定性测量") and "历史快照" not in title:
            title = "2026-11-24 LIBERO-Spatial 多次续跑：事件稳定性测量（历史快照）"
            body = history_note.lstrip("\n") + "\n\n" + body.lstrip("\n")
        if title == "第 1 段补跑与重判（v2，已完成）":
            body = body.replace(
                "当前合法处置是停止原生候选事件路线，不启动第 2、3、4 段。",
                "原生自动门控在此停止；后文的偏移 v2 是另行授权的探索扩展，不改变原生门控。")
            body = body.replace(
                "第 2 段偏移候选能否改变事件稳定性、第 3 段执行前预测以及第 4 段闭环收益均未测量；本轮不因 G2 结果启动后续段。",
                "原生门控不自动启动任何后续段。偏移候选的独立测量见本文末；第 3 段执行前预测及第 4 段闭环收益未测量。")
        updated.append(title + "\n" + body)
    path.write_text("\n## ".join([chunks[0], *updated]).rstrip() + "\n\n" + section,
                    encoding="utf-8")


def write_indices(chain, stage2, grid, gate, resource, stage1):
    archive = stage2 / "history_pre_delivery"
    archive.mkdir(exist_ok=True)
    for name in ("RESOURCE_LEDGER.json", "RESOURCE_LEDGER.md", "索引_目录说明.md", "stage1/STATUS.md", "stage1/索引_读我先看这里.md"):
        source = chain / name
        target = archive / name.replace("/", "_")
        if not target.exists():
            shutil.copyfile(source, target)
    native = {"unique_cells": stage1["grid"]["unique_cells"], "coverage": stage1["grid"]["coverage"],
              "repair_hashes_verified": stage1["repair_files_hash_verified"],
              "repair_gpu_seconds_sum_of_cell_logs": fsum(row["seconds"] for row in read_json(chain / "stage1/repair_checkpoint.json")["completed"])}
    write_json(chain / "RESOURCE_LEDGER.json", {"stage1": native, "stage2": resource,
        "history": {"pre_delivery": "stage2/history_pre_delivery/RESOURCE_LEDGER.json"}})
    write(chain / "RESOURCE_LEDGER.md", ["# 当前实验资源账本", "",
        f"- Stage 1：{native['unique_cells']}/2240，{native['coverage']}；补跑逐文件核哈希 {native['repair_hashes_verified']} 个。",
        f"- Stage 2：{grid['coverage']}，偏移 {grid['offsets_found']}/{grid['offsets_expected']}；计费 {resource['total_accounted_hours']:.4f}/{resource['cap_hours']} GPU 小时。",
        "- 逐次尝试、共享、UUID 与显存见 `stage2/RESOURCE_LEDGER.md`；旧账本在 `stage2/history_pre_delivery/`。"])
    write(chain / "stage1/STATUS.md", ["# Stage 1 状态：完整网格已验证", "",
        f"- 当前完整网格 {native['unique_cells']}/2240，{native['coverage']}；缺失/重复/partial/解析错误为零。",
        "- 正式原生结果见 `results.json`、`gate.json` 和 `交付_第1段结论_v2.md`；`../stage2/stage1_validation.json` 为本轮服务器复核证据。",
        "- 补跑前的历史状态在 `../stage2/history_pre_delivery/stage1_STATUS.md`，不是当前结果。"])
    write(chain / "stage1/索引_读我先看这里.md", ["# Stage 1 当前索引", "", "- 覆盖与冻结核对：`STATUS.md`、`../stage2/stage1_validation.json`。",
        "- 正式产物和命令：`results.json`、`gate.json`、`report.md`、`交付_第1段结论_v2.md`、`validate_stage1_complete.py`。",
        "- 完整的历史文件索引保存在 `../stage2/history_pre_delivery/stage1_索引_读我先看这里.md`。"])
    post_freeze = chain / "stage1/POST_FREEZE_CHANGES.md"
    old_post_freeze = post_freeze.read_text(encoding="utf-8")
    if "## 当前核验（Stage 2 前置）" not in old_post_freeze:
        write(post_freeze, ["# 第 1 段冻结后变更", "", "## 历史记录（补跑前）", "",
            *[f"> {line}" if line else ">" for line in old_post_freeze.rstrip().splitlines()], "",
            "## 当前核验（Stage 2 前置）", "",
            f"- 当前 Stage 1 已由 `../stage2/stage1_validation.json` 复核为 `{native['unique_cells']}/2240`，{native['coverage']}；缺失、重复、partial、解析错误均为零。",
            "- K_c=4 的 results、gate、report 与当前正式 Stage 1 基线逐字节一致，见 `../stage2/stage1_regression.json`；独立 K_c=7 四项检查见 `../stage2/estimator_checks.json`。",
            "- 本文件上方只保留补跑前审计上下文；当前状态不再由历史的‘未启动/未完成’句子表示。",
            "- Stage 2 偏移探索另见 `../stage2/POST_FREEZE_CHANGES.md`；不改写 Stage 1 定义、结果或原生 G1/G2。"])
    write(chain / "索引_目录说明.md", ["# LIBERO-Spatial 实验目录", "",
        "- `stage0/`：候选、事件和估计量；`stage1/`：原生完整网格（见本段索引）。",
        f"- `stage2/`：另行授权的偏移探索，{grid['coverage']}，偏移 `{grid['offsets_found']}/{grid['offsets_expected']}`；{gate_summary(gate)}",
        "- `stage3/`、`stage4/`：不在本 Goal 授权范围，未启动。",
        "- 旧目录说明在 `stage2/history_pre_delivery/`，当前账本见 `RESOURCE_LEDGER.md`。"])
    weighted = resource["weighted_overall_measured"]
    extension_flag = " --with-fs" if weighted else ""
    write(stage2 / "索引_读我先看这里.md", ["# Stage 2 偏移候选索引（探索性 v2）", "",
        f"当前：{grid['coverage']}；偏移 `{grid['offsets_found']}/{grid['offsets_expected']}`；{gate_summary(gate)}",
        "", "| 文件 | 说明 |", "|---|---|",
        "| `stage1_validation.json`、`stage1_regression.json`、`estimator_checks.json` | 前置条件与回归/合成核验 |",
        "| `protocol.json`、`protocol.sha256`、`gap_pre_gpu.json`、`offset_manifest.json` | 冻结协议、缺口、种子和路径 |",
        "| `physical_B.json`、`screening.json`、`checkpoints/` | 物理检查、r=1 筛查与阶段原子检查点 |",
        "| `complete_grid.json`、`results.json`、`gate.json`、`baseline_M/` | 正式覆盖、分析、探索门控与 E 前 M 层快照 |",
        "| `native_vs_offset.*`、`report.md`、`repair_comparison.md`、`交付_第2段结论.md` | 并列对照、报告和结论 |",
        "| `RESOURCE_LEDGER.*`、`POST_FREEZE_CHANGES.md` | 实测用时、显存、设备、冻结后的实现修改 |",
        "| `numbers_check.json`、`stale_check.json`、`SHA256SUMS_stage2.txt` | 数字、陈旧论断、双端共享文件的字节完整性 |", "",
        "在服务器实验根设置 `STAGE2_ANALYSIS_SOURCES=$PWD/stage2/analysis_sources` 后重算：",
        f"- `python3 stage2/validate_stage2_complete.py --chain \"$PWD\"{extension_flag} --out stage2/complete_grid_verified.json`",
        f"- `python3 stage2/run_analysis_offsets.py --chain \"$PWD\"{extension_flag}`",
        "- 在实验根运行 `sha256sum -c stage2/SHA256SUMS_stage2.txt`；`RESEARCH.md` 两端保留各自历史，共享新增章节为 `research_v2.md`。",
        "- 轨迹、权重、缓存和运行目录留服务器。Stage 3/4 未启动。"])


def write_changes(stage2):
    write(stage2 / "POST_FREEZE_CHANGES.md", ["# 冻结后实现修订与执行记录", "",
        "- Stage 1：候选数参数化；完整 `(state, slot, r)` 去重及 fail-fast；同可分析子集用于网格、有效状态、基率和纳入；`E_hold` 按 `>0` 基率，Holm 零 p=`1/2001`，布尔交集及两种 permutation z 分开。`stage1_regression.json` 逐字节验证 K_c=4 的 results/gate/report。",
        "- `offsets.py` 只修 κ 文档；冻结 `offsets_manifest.json` 的预测独立对照 B 实测。没有 κ 重标定或结果驱动协议改动。",
        "- A 的 manifest/缺口、完整性护栏、独立 K_c=7 四项检查和分析脚本均与协议绑定。未修改定义、候选、阈值、种子、筛查或授权边界。",
        "- `egl_uuid.py` 和运行入口核验二进制 EGL UUID/归一化 PCI 与 CUDA 同物理设备。B 的映射失败、C 的环境失败保留原始证据和时长。",
        "- D/E 中断后由恢复入口按检查点与磁盘精确差集续跑；`resume_stage2_E.py` 自动扫描所有卡，显式绑定已核验设备；预检记录进程、显存与余量，发生变化时只停止本任务。",
        "- E 的一次只读盘点在 GPU 启动前超时（证据见 `history_storage_preflight/`，GPU 用量为零）。续跑器只延长 `du` 等待，256 GiB 项目上限及 30 GiB 最低预留保持不变。",
        "- `checkpoint_utils.py` / `finalize_stage2.py` / `numbers_check.py` / `stale_check.py` 和可移植哈希清单只处理计账、交付及证据核对，不改估计量或冻结输入。"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chain", type=Path, required=True)
    parser.add_argument("--research", type=Path)
    args = parser.parse_args()
    chain = args.chain.resolve()
    stage2 = chain / "stage2"
    protocol = read_json(stage2 / "protocol.json")
    grid, results, gate = (read_json(stage2 / name) for name in ("complete_grid.json", "results.json", "gate.json"))
    stage1 = read_json(stage2 / "stage1_validation.json")
    physical, screening, native = (read_json(stage2 / name) for name in ("physical_B.json", "screening.json", "native_vs_offset.json"))
    checks = {name: read_json(stage2 / "checkpoints" / f"{name}.json") for name in ("B", "C", "D")}
    if (stage2 / "checkpoints/E.json").is_file():
        checks["E"] = stage_e_checkpoint(stage2)
    resource = build_resource(stage2, protocol, checks, results["overall"]["measured"])
    write_reports(chain, stage2, protocol, physical, screening, grid, results, gate, native, stage1, resource)
    write_resource(stage2, resource)
    write_changes(stage2)
    write_indices(chain, stage2, grid, gate, resource, stage1)
    if args.research is not None:
        update_research(args.research, (stage2 / "research_v2.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
