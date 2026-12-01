import csv
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(r"LOCAL_WORKSPACE")
OUTPUT = ROOT / "outputs" / "carry_event_blind_audit_20261120"
AUDIT = ROOT / "outputs" / "libero_spatial_action_consequence_20261116" / "revision_20261118" / "delivery_20261119" / "final_audit"


def load_json(name):
    return json.loads((AUDIT / name).read_text(encoding="utf-8"))


def write_csv(path, rows, fieldnames):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main():
    OUTPUT.mkdir(parents=True, exist_ok=False)
    states = load_json("states.json")
    pairs = load_json("pairs.json")
    candidates = load_json("candidates.json")
    by_id = {row["candidate_id"]: row for row in candidates}
    state_by_id = {row["state_id"]: row for row in states}

    nondev_mixed = {row["state_id"] for row in states if row["mixed"] and row["partition"] != "development"}
    dev_mixed = {row["state_id"] for row in states if row["mixed"] and row["partition"] == "development"}
    counterexample_state = "state_77e17c0bab74b37cb0b802f7af24572d"
    selected_states = nondev_mixed | dev_mixed | {counterexample_state}

    selected_pairs = [row for row in pairs if row["state_id"] in selected_states]
    selected_candidate_ids = set()
    for row in selected_pairs:
        selected_candidate_ids.update((row["left"], row["right"]))
    selected_candidate_ids.update(
        row["candidate_id"] for row in candidates if row["state_id"] in selected_states
    )

    protocol = f"""# 携带事件盲标协议

固定时间：{datetime.now(timezone.utc).isoformat()}

## 目的与边界

本次只检验现有 LIBERO-Spatial 候选动作块是否产生可重复、可观察的目标携带后果。只读本地索引和已存在产物；不采集、下载、训练、启动 GPU、运行正式 test，也不修改 raw、commit 或既有报告。候选对不是独立样本，汇总按状态、来源和任务分层。

## 预先固定的事件规则

事件协议在查看任何最终成功标签前固定。目标对象必须由任务语义明确；若任务不是目标抓取/搬运阶段，事件适用性为 `not_applicable`。

- `target_contact_start`：`finger_contacts` 中至少一个目标指接触从 false 到 true 的首个轨迹时刻；夹爪动作本身不构成接触。
- `target_motion_start`：目标位置相对分支起点的平移超过 0.002 m，且连续两步同向/跟随夹爪运动；单帧变化不计入。
- `carry_start`：接触已建立，且目标与夹爪相对位置在连续 3 个轨迹状态中保持在 0.015 m 内，同时目标运动方向与夹爪平移方向余弦相似度至少 0.5。若夹爪平移小于 0.003 m，则仅记录接触，不判定携带。
- `carry_lost`：曾满足 `carry_start` 后，连续 3 个状态不再满足接触或相对位置/跟随条件。未曾建立携带不能记为丢失。
- `carry_status`：只能使用 `not_applicable`、`no_carry_established`、`carry_established_and_maintained`、`carry_established_then_lost`、`uncertain`。

## 时间对齐

每条分支起点为 `t=0`。记录 `t+16` 是否已有各事件；事件位置分为 `within_first_16`、`at_block_boundary`、`continuation`、`never_observed`、`cannot_determine`。候选对的首次物理差异取两条事件序列首次不同的时刻；这与最终成功揭示时刻分开。

## 盲标规则与泄漏记录

盲标表不写 `success`、`success_any`、终止标签、成功/失败文件名或可直接推断结果的字段。匿名候选 ID 保留为冻结 candidate hash；不使用 slot 作为事件结论。先封存盲标，再生成带最终结果的配对汇总。{len(list(OUTPUT.glob('*')))}

本地数据核对发现：正式 Spatial HDF5 不在本工作区；索引中的 `raw` 路径指向服务器 `/home/Data3/...`。本地存在的 QA JSON 只有逐步字段一致性布尔检查，没有 `object_pose`、`finger_contacts` 数值序列。因此本次不能安全完成物理盲标，所有事件字段固定为 `missing_data`/`cannot_determine`，而不是推测值。该风险在协议固定后记录，未因最终结果修改规则。
"""
    (OUTPUT / "protocol.md").write_text(protocol, encoding="utf-8")

    manifest_fields = ["state_id", "source_group", "partition", "task", "decision_step", "candidate_anon_id", "pair_type", "blind_status"]
    manifest_rows = []
    for cid in sorted(selected_candidate_ids):
        row = by_id[cid]
        state = state_by_id[row["state_id"]]
        manifest_rows.append({
            "state_id": row["state_id"], "source_group": row["source_group"], "partition": row["partition"],
            "task": row["task"], "decision_step": row["decision_step"], "candidate_anon_id": cid,
            "pair_type": "mixed_state" if state["mixed"] else "same_result_control_or_counterexample",
            "blind_status": "sealed_without_final_label",
        })
    write_csv(OUTPUT / "candidate_manifest.csv", manifest_rows, manifest_fields)

    event_fields = ["state_id", "source_group", "partition", "task", "decision_step", "candidate_anon_id", "target_contact_start", "target_motion_start", "carry_start", "carry_lost", "t_plus_16_status", "event_phase", "carry_status", "applicability", "confidence", "notes"]
    event_rows = []
    for row in manifest_rows:
        event_rows.append({**{key: row[key] for key in ["state_id", "source_group", "partition", "task", "decision_step", "candidate_anon_id"]},
            "target_contact_start": "missing_data", "target_motion_start": "missing_data", "carry_start": "missing_data", "carry_lost": "missing_data",
            "t_plus_16_status": "cannot_determine", "event_phase": "cannot_determine", "carry_status": "uncertain",
            "applicability": "cannot_determine", "confidence": "none", "notes": "No local HDF5/object_pose/finger_contacts numeric trajectory; blind label sealed without final outcome."})
    write_csv(OUTPUT / "event_annotations_blinded.csv", event_rows, event_fields)

    pair_fields = ["state_id", "source_group", "partition", "task", "pair_type", "candidate_a", "candidate_b", "outcome_a_revealed", "outcome_b_revealed", "event_a", "event_b", "carry_state_divergence", "divergence_within_first_16", "first_physical_divergence", "key_contrast", "notes"]
    pair_rows = []
    for pair in selected_pairs:
        a, b = by_id[pair["left"]], by_id[pair["right"]]
        pair_rows.append({
            "state_id": pair["state_id"], "source_group": pair["source_group"], "partition": pair["partition"], "task": a["task"],
            "pair_type": "mixed_outcome" if pair["mixed"] else "same_outcome_control",
            "candidate_a": pair["left"], "candidate_b": pair["right"], "outcome_a_revealed": str(a["success"]).lower(), "outcome_b_revealed": str(b["success"]).lower(),
            "event_a": "uncertain_missing_trajectory", "event_b": "uncertain_missing_trajectory", "carry_state_divergence": "cannot_determine",
            "divergence_within_first_16": "cannot_determine", "first_physical_divergence": "cannot_determine", "key_contrast": "cannot_determine",
            "notes": "Final outcome revealed only after blinded table was sealed; no physical event conclusion due absent local trajectory values."
        })
    write_csv(OUTPUT / "pair_annotations.csv", pair_rows, pair_fields)

    counts = Counter(row["pair_type"] for row in pair_rows)
    by_partition = Counter(row["partition"] for row in pair_rows)
    summary = {
        "status": "inconclusive_missing_local_trajectory",
        "blind_label_status": "sealed_before_outcome_reveal",
        "outcome_reveal_status": "revealed_in_pair_table_only",
        "data_scope": {"nondevelopment_mixed_states": len(nondev_mixed), "development_mixed_states": len(dev_mixed), "counterexample_state": counterexample_state, "selected_candidates": len(manifest_rows), "selected_pairs": len(pair_rows)},
        "pairs": {"mixed_outcome": counts["mixed_outcome"], "same_outcome_control": counts["same_outcome_control"], "by_partition": dict(by_partition), "event_divergence_observed": 0, "event_divergence_missing": len(pair_rows)},
        "events": {"target_contact_start": "missing_data", "target_motion_start": "missing_data", "carry_start": "missing_data", "carry_lost": "missing_data", "uncertain": len(event_rows), "not_applicable": 0, "missing_data": len(event_rows)},
        "limitations": ["Formal Spatial HDF5 is absent locally; indexed server paths are not read.", "QA JSON records field equality booleans, not trajectory values.", "No event rate, timing rate, or mixed-vs-same discriminative comparison is estimable.", "No model prediction or execution gain is evaluated."],
    }
    (OUTPUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    report = f"""# 携带事件候选后果检验

## 结论

本次不能回答“携带/接触/丢失”在现有本地数据中是否形成可重复事件，因为本地没有正式 Spatial HDF5 轨迹值。已完成的是候选范围冻结、盲标规则固定、盲表封存和标签揭示后的配对清单；没有把缺失数据写成事件阴性或阳性。

## 样本与盲标

- 非 development 混合成败状态：{len(nondev_mixed)}；development 方向性复核状态：{len(dev_mixed)}。
- 封存候选：{len(manifest_rows)}；配对：{len(pair_rows)}，其中混合成败 {counts['mixed_outcome']}、同结果对照 {counts['same_outcome_control']}。
- 盲标文件 `event_annotations_blinded.csv` 不含最终标签；事件列均为 `missing_data`/`cannot_determine`/`uncertain`。
- 最终标签仅在 `pair_annotations.csv` 中揭示，用于保留配对类型，不用于反向修改事件协议。

## 为什么不能做物理标注

正式索引只给出服务器 raw 路径和哈希；本地 `outputs` 中没有对应 HDF5。QA JSON 只证明某些字段在恢复比较中相等，例如 `object_pose` 和 `finger_contacts` 检查通过，但没有逐帧数值。没有数值就无法按预先固定阈值判断首次接触、目标运动、持续携带或丢失，也无法判断事件在前 16 步还是续策略阶段发生。

## 不可推出的结论

本次不能估计混合成败对与同结果对的携带分叉率，不能区分“未建立携带”和“建立后丢失”，不能判断事件是否值得作为 WAM 辅助输出，也不能训练或宣称执行收益。`{counterexample_state}` 只被保留为全成功反例的候选状态，未作物理结论。

## 设计决定

在取得本地可读的正式轨迹前，淘汰的是“用索引/最终标签推断前 16 步携带失败”的做法，而不是淘汰携带事件本身。下一次只需提供现有 raw 的只读本地挂载或等价逐帧提取物；无需重新采集。届时应直接运行本协议固定的事件规则，再按状态、来源、任务汇总。
"""
    (OUTPUT / "report.md").write_text(report, encoding="utf-8")
    print(OUTPUT)


if __name__ == "__main__":
    main()
