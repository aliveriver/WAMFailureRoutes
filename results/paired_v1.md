# Paired v1 正式评分

448 条已采集的续跑在采集完成后用审阅过的评分修补版进行 CPU 评分；没有重做采集或改动冻结清单。结果状态为 `development_new_continuations`，评价覆盖 14 个留出状态、8 个留出来源组；不是新来源外部验证。只使用实际新续跑的报告，不把合成验证或历史 CPU 重放混作正式结果。

| 读出 | 接触 Brier / AUROC | 抬起 Brier / AUROC | 保持 MAE（帧） | 滑落 Brier / AUROC |
|---|---:|---:|---:|---:|
| [动作＋本体状态](paired_v1/action_proprio_ridge_report.md) | 0.0702 / 0.9583 | 0.1163 / 0.8529 | 12.78 | 0.0136 / 0.3554 |
| [当前 RGB](paired_v1/current_rgb_ridge_report.md) | 0.0689 / 0.9063 | 0.1202 / 0.7183 | 15.82 | 0.0066 / 0.3313 |
| [Cosmos 未来 RGB](paired_v1/cosmos_future_ridge_report.md) | 0.2294 / 0.8299 | 0.3634 / 0.5774 | 22.93 | 0.0138 / 0.2831 |

H2 所有事件均不具备检验资格；H3 的主要区间含零；H4 事件修复只在 4/14 个留出状态实际改变动作，与不修改、随机修改的平均成功率同为 0.7813。逐项报告使用的是按来源聚类的区间。

| 封印 | SHA-256 |
|---|---|
| 冻结协议 | `a7fdb88d09427b83119bfbcba9ac59fe080edc1c1e7c4b558dc93eaae2d62a58` |
| 原始采集代码 | `cd5d14c9874f2c6bd00817c82b91b579fc9b29334f2bfff700a132da86327327` |
| 评分修补代码 | `f4bb112b589de60ccb95c3ba71a27233c9e9159de04b73cde1f9ed659a80c5f4` |
| 冻结试验清单 | `7ef80accb65702780ccd77b244b28138612e45ebc2dffe01441c38ca496a2d8e` |
