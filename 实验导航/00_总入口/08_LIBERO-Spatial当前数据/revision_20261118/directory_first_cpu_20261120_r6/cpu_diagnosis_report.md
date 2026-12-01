# 当前 80 组数据 CPU 诊断

时间：2026-11-19T16:59:46.347003+00:00

## 事实

- 固定 development 分母为 20 个来源，实际读取 564 条候选、141 个完整四候选状态。
- development 有 7 个异结果状态、22 个异结果无序配对，来源 5 个；门槛 40/16/8 仍失败。
- 四候选同一状态的 primary、wrist、proprio、起点 sim_state 均做了逐状态一致性检查；动作哈希逐状态唯一。详见 `development_state_table.json`。
- 开发区失败/成功为 44/520；任务、来源组和 decision_step 分布保留在 `development_task_summary.json` 与 `shortcut_audit.json`。

## 解释边界

- 动作统计可显示标签关联，不能单独说明模型理解了视觉后果；candidate slot、任务和来源组都是可能的捷径。
- 当前批没有同动作重复执行，因此不能估计“自然重复噪声”基线，也不能声称 t+16 图像差异已经超过该基线。
- t+16 标签与最终标签有 456/564 条不一致；最终成功覆盖整条分支，不能直接当作 t+16 不可逆失败。

## 决定

当前 development gate 仍 fail，暂不进入后果预测训练或新增采集。保留 LIBERO-Spatial 作为下一条主路线候选，先做分层、独立来源和失败覆盖协议设计。
