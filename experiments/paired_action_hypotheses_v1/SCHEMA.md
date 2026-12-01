# JSONL 数据 schema

每行必须是对象，且包含：

```json
{
  "source_group": "source-001",
  "state_id": "state-001",
  "task": "task_name",
  "candidate_id": "candidate-a",
  "candidate_slot": 0,
  "repeat_id": 0,
  "initial_conditions": {"start_contact": 0, "start_lifted": 0, "remaining_horizon": 220},
  "action": [[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0]],
  "model_input": {"observation": {"proprio": [0.0]}, "language": "..."},
  "outcome": {
    "success": true,
    "events": {"E_contact": 1, "E_lift": 1, "E_hold": 12, "E_drop": 0},
    "observed_at_ns": 1760000000000000000
  }
}
```

`action` 必须是有限的 `16 x 7` 数值矩阵，默认范围 `[-1, 1]`。`model_input` 不得递归包含 `success`、`events`、`truth`、`future`、`outcome`、`label` 等保留键；模型 adapter 不接收 `outcome`。`outcome.events.E_hold` 可以是非负连续值，其余事件必须是 0/1；`success` 必须是布尔值。

单位身份是五元组 `(source_group, state_id, candidate_id, candidate_slot, repeat_id)`；候选身份是前三项，slot 必须在每个状态连续覆盖 `0..candidate_count-1`。本草案固定 repeat 0/1 为选择列、2/3 为评价列；两组必须完整且不相交。经验可靠性选择要求至少两个选择重复。

`initial_conditions` 必须在同一状态所有候选/重复间一致。它包括 Stage 0 冻结的 `start_contact`、`start_lifted` 与剩余时域；资格计算按冻结估计量剔除已接触的 L1 状态和已抬起的 L2 状态。`E_drop` 基率门槛使用 `E_lift ∧ E_drop` 联合率。

训练输入以 `outcome` 字段缺席的 JSONL 提供。执行后结果作为独立文件关联，不能把带有 outcome 的行传给 predictor/generator。`observed_at_ns` 必须来自采集端 UTC Unix epoch 纳秒，与 ledger 使用的系统时钟同一时间基准；若采集端只能提供单调时钟，须额外绑定可验证的 UTC 映射，否则时间顺序校验拒绝执行。本地合成案例仅用于测试，不可用于真实时间顺序验证。

