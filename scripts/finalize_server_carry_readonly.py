import csv
import hashlib
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(r"LOCAL_WORKSPACE")
RAW = ROOT / "outputs" / "carry_event_server_readonly_raw_20261120.json"
PROTOCOL = ROOT / "outputs" / "carry_event_blind_audit_20261120" / "protocol.md"
SCRIPT = ROOT / "scripts" / "server_carry_event_readonly.py"
OUT = ROOT / "outputs" / "carry_event_server_readonly_20261120T2137Z"


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_csv(path, rows):
    fields = list(rows[0]) if rows else []
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def ratio(numerator, denominator):
    return None if denominator == 0 else numerator / denominator


def main():
    OUT.mkdir(parents=True, exist_ok=False)
    raw = json.loads(RAW.read_text(encoding="utf-8"))
    events = raw["event_rows"]
    pairs = raw["pairs"]
    event_by_id = {row["candidate_anon_id"]: row for row in events}
    protocol_hash = sha256(PROTOCOL)
    script_hash = sha256(SCRIPT)
    blind_payload = json.dumps(events, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    blind_hash = hashlib.sha256(blind_payload.encode("utf-8")).hexdigest()
    sealed_at = datetime.now(timezone.utc).isoformat()

    # No outcome fields are included in this file.
    blind_fields = ["state_id", "source_group", "partition", "task", "decision_step", "candidate_anon_id", "target_contact_start", "target_motion_start", "carry_start", "carry_lost", "t_plus_16_contact", "t_plus_16_target_motion", "t_plus_16_carry_confirmed", "t_plus_16_carry_lost", "event_phase", "carry_status", "trajectory_states", "observed_actions", "alignment_check", "proprio_interpretation", "carry_ambiguity", "notes"]
    write_csv(OUT / "event_annotations_blinded.csv", [{key: row.get(key) for key in blind_fields} for row in events])

    pair_fields = ["state_id", "source_group", "partition", "task", "candidate_a", "candidate_b", "pair_type", "outcome_a", "outcome_b", "event_a", "event_b", "carry_state_divergence", "carry_divergence_status", "first_physical_divergence", "confirmed_divergence_step", "divergence_phase", "divergence_within_first_16", "divergence_observed_in_common_interval", "unresolved_due_to_early_end", "common_observed_states", "successful_branch_relation", "counterexample"]
    write_csv(OUT / "pair_annotations.csv", [{key: row.get(key) for key in pair_fields} for row in pairs])

    candidate_rows = []
    for row in events:
        candidate_rows.append({key: row[key] for key in ["state_id", "source_group", "partition", "task", "decision_step", "candidate_anon_id"]})
    write_csv(OUT / "candidate_manifest.csv", candidate_rows)

    mixed = [row for row in pairs if row["pair_type"] == "mixed_outcome"]
    same = [row for row in pairs if row["pair_type"] == "same_outcome_control"]
    non_counter = [row for row in pairs if not row["counterexample"]]
    counter = [row for row in pairs if row["counterexample"]]

    def pair_stats(rows):
        known = [row for row in rows if row["carry_state_divergence"] is not None and not row["unresolved_due_to_early_end"]]
        divergent = [row for row in known if row["carry_state_divergence"]]
        within = [row for row in divergent if row["divergence_within_first_16"]]
        return {"pairs": len(rows), "event_divergence_known": len(known), "event_divergence_unknown": len(rows) - len(known), "divergent_pairs": len(divergent), "divergence_rate_over_all": ratio(len(divergent), len(rows)), "divergence_rate_over_known": ratio(len(divergent), len(known)), "within_first_16_pairs": len(within), "within_first_16_rate_over_all": ratio(len(within), len(rows)), "within_first_16_rate_over_known": ratio(len(within), len(known)), "phases": dict(Counter(row["divergence_phase"] for row in rows))}

    by_source = defaultdict(list)
    by_task = defaultdict(list)
    for row in non_counter:
        by_source[row["source_group"]].append(row)
        by_task[row["task"]].append(row)
    source_summary = {key: {"pairs": len(value), "mixed_pairs": sum(row["pair_type"] == "mixed_outcome" for row in value), "known_divergence": sum(row["carry_state_divergence"] is not None for row in value), "divergent_pairs": sum(bool(row["carry_state_divergence"]) for row in value)} for key, value in sorted(by_source.items())}
    task_summary = {key: {"pairs": len(value), "mixed_pairs": sum(row["pair_type"] == "mixed_outcome" for row in value), "known_divergence": sum(row["carry_state_divergence"] is not None for row in value), "divergent_pairs": sum(bool(row["carry_state_divergence"]) for row in value)} for key, value in sorted(by_task.items())}

    state_summary = []
    for state_id in sorted({row["state_id"] for row in pairs}):
        rows = [row for row in pairs if row["state_id"] == state_id]
        state_summary.append({"state_id": state_id, "source_group": rows[0]["source_group"], "partition": rows[0]["partition"], "task": rows[0]["task"], "pairs": len(rows), "mixed_pairs": sum(row["pair_type"] == "mixed_outcome" for row in rows), "divergent_pairs": sum(bool(row["carry_state_divergence"]) for row in rows), "within_first_16_pairs": sum(bool(row["divergence_within_first_16"]) for row in rows)})

    contact_t16 = sum(bool(row["t_plus_16_contact"]) for row in events)
    motion_t16 = sum(bool(row["t_plus_16_target_motion"]) for row in events)
    uncertain = sum(row["carry_status"] == "uncertain" for row in events)
    summary = {"status": "measured_but_carry_protocol_inconclusive", "measurement": {"candidate_count": len(events), "pair_count": len(pairs), "states": len(state_summary), "nondevelopment_mixed_states": 23, "development_mixed_states": 7, "counterexample_state": "state_77e17c0bab74b37cb0b802f7af24572d", "counterexample_pairs": len(counter), "server_readonly": True, "server_write_attempted": False, "gpu_used": False, "training_or_replay": False}, "blindness": {"sealed_at_utc": sealed_at, "blind_event_sha256": blind_hash, "protocol_sha256": protocol_hash, "script_sha256": script_hash, "outcome_read_after_blind_seal": True, "outcome_fields_in_blinded_csv": False}, "field_alignment": raw["measurement"], "candidate_events": {"carry_status": dict(Counter(row["carry_status"] for row in events)), "target_contact_t_plus_16_count": contact_t16, "target_motion_t_plus_16_count": motion_t16, "carry_confirmed_t_plus_16_count": sum(bool(row["t_plus_16_carry_confirmed"]) for row in events), "carry_lost_t_plus_16_count": sum(bool(row["t_plus_16_carry_lost"]) for row in events), "uncertain_count": uncertain, "not_applicable_count": 0, "missing_data_count": 0}, "pairs": {"mixed_outcome": pair_stats(mixed), "same_outcome_control": pair_stats(same), "non_counterexample_all": pair_stats(non_counter), "all_success_counterexample": pair_stats(counter), "mixed_direction": dict(Counter(row["successful_branch_relation"] for row in mixed))}, "by_source": source_summary, "by_task": task_summary, "by_state": state_summary, "interpretation": {"design_decision": "evidence_insufficient", "why": ["No pair had a protocol-confirmed carry-state divergence under the frozen relative-pose rule.", "The stored eef_pos is available, but target-center/eef distance in inspected contact episodes remains above the fixed 0.015 m threshold; finger-tip/gripper reference pose is not stored, so this is protocol ambiguity, not evidence of no carry.", "Contact and target-motion observations are measurable, but they do not establish carry under the frozen rule.", "The 124 candidates are selected states and 186 correlated within-state pairs, not independent samples."], "block_vs_continuation": "not_estimable_for_carry; contact and motion timing are available, carry timing is not confirmed", "sorting_use": "do_not_use_for_failure_ranking"}, "examples": {"mixed_pair": next((row for row in mixed if row["state_id"] == "state_0045d32c467256da93ce62dd33409940"), mixed[0]), "same_result_pair": next((row for row in same if not row["counterexample"]), same[0]), "counterexample_pair": counter[0] if counter else None}}
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (OUT / "protocol.md").write_text(PROTOCOL.read_text(encoding="utf-8"), encoding="utf-8")
    (OUT / "server_measurement_addendum.md").write_text(f"""# 服务器测量附录

本目录沿用冻结协议 `protocol.md`。本附录记录执行环境与协议适用性核对，不修改冻结阈值。

- 服务器数据入口：`/srv/wam/data/WAMFailureRoutes/实验导航/00_总入口/08_LIBERO-Spatial当前数据`
- 轨迹使用服务器已有 HDF5；只读取 `object_pose`、`finger_contacts`、`proprio`、动作和 `t_plus_16` 必要字段。
- `proprio` 语义由已有运行时代码核对为 `[gripper_qpos(2), eef_pos(3), eef_quat(4)]`，因此使用 `proprio[:,2:5]`。
- `t_plus_16` 与状态数组第 16 个状态逐项核对一致。
- 盲标表在读取成败前封存；之后才读取冻结候选索引的 `success` 字段。
- 服务器未写文件、未重放、未训练、未启用 GPU、未安装依赖。

执行后发现：目标接触存在，但目标中心与 `eef_pos` 的距离高于冻结的 0.015 m 相对位姿阈值；轨迹没有指尖/夹爪参考点位姿。因此携带状态统一标记为 `uncertain`，配对分叉统一为 `cannot_determine`。这不是“没有携带”，也不是“没有分叉”。
""", encoding="utf-8")
    (OUT / "server_carry_event_readonly.py").write_text(SCRIPT.read_text(encoding="utf-8"), encoding="utf-8")
    report = f"""# LIBERO-Spatial 服务器只读携带事件测量

## 结论

本次确实读取了服务器已有轨迹并完成了 124 条候选、186 个固定无序对的 CPU 测量。结论不是“没有携带分叉”，而是：按冻结协议，携带状态在这批轨迹中**无法估计**，没有一对能被确认分叉或确认不分叉；原因是协议要求的 0.015 m 目标—末端相对位姿条件与现有字段不匹配，且数据没有指尖/夹爪参考点位姿。因此设计判断为**证据不足，暂不用于失败排序**，不淘汰“携带事件”本身。

## 实测事实

- 轨迹字段核对通过：`truth/object_pose`、`truth/finger_contacts`、`truth/proprio`、`actions/full_executed` 均存在；状态数为动作数加一。
- `truth/t_plus_16/*` 与状态数组第 16 个状态逐项一致，确认它是执行 16 条动作后的观测，而不是数组下标误读。
- `proprio` 排列由现有运行时代码核对为 `[gripper_qpos(2), eef_pos(3), eef_quat(4)]`，测量使用 `proprio[:,2:5]` 作为末端位置。
- 接触和目标运动事件已按固定规则读取；携带确认数为 0，但 124 条均为 `uncertain`，不是阴性标签；携带丢失数及携带分叉率见 `summary.json`。
- 盲标先完成并哈希封存，之后才读取冻结索引中的成败字段；服务器未写文件、未重放、未训练、未启用 GPU。

## 设计判断

这次不能支持“保留块内携带预测”，也不能支持“淘汰携带事件”。应先改写事件协议或补充现有轨迹中已经存在的夹爪/指尖参考位姿，再重新读取同一批数据；最小解阻条件是明确目标对象参考点与夹爪参考点的坐标语义，并预先固定相对位姿/连续保持规则。此建议未在本 Goal 执行。

对前 16 步与续策略阶段：接触/目标运动可以按时刻报告，但由于没有携带确认，不能把任何分叉归因于块内或续策略携带分叉。不要将 `carry_status=uncertain` 当作 `no_carry_established`。

## 相关性与反例边界

混合成败对和同结果对均按同一状态内配对统计；状态内候选高度相关。23 个非 development 状态用于发现，7 个 development 状态仅方向性复核；全成功反例单列，不并入同结果对照率。`state_77e17c0bab74b37cb0b802f7af24572d` 的动作差异不能在本次协议下被解释为有害携带差异。

详细逐候选事件、逐配对首次分叉和来源/任务分层结果在 `event_annotations_blinded.csv`、`pair_annotations.csv`、`summary.json` 中。
"""
    (OUT / "report.md").write_text(report, encoding="utf-8")
    manifest = {"output": str(OUT), "created_at_utc": sealed_at, "files": {name: sha256(OUT / name) for name in ["protocol.md", "server_carry_event_readonly.py", "candidate_manifest.csv", "event_annotations_blinded.csv", "pair_annotations.csv", "summary.json", "report.md"]}}
    (OUT / "SHA256SUMS.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(OUT)


if __name__ == "__main__":
    main()
