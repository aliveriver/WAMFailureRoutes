# 2026-11-09 冻结 Cosmos 未来读出对照

入口为 report.md、delivery.json、independent_review/REVIEW.md。

Cosmos生成器和RGB编码器冻结，仅训练读出。runs按数据池／结构／评分器seed组织。
primary为主要数据池，wrist_tilt_holdout为预设家族留出池。

|结构名|含义|
|---|---|
|current_single_future_transformer|当前图像＋单候选未来|
|current_dual_future_transformer|当前图像＋普通双候选未来|
|current_matched_dual_future_difference|当前参照匹配＋双未来差分|
|current_dual_action_transformer|当前图像＋两候选动作强基线|

candidates.jsonl、pairs.jsonl与cache_index.json定义既有集合；shared_cache.h5及关联特征供后续轮次复用。
smoke为工程检查；evaluation_predictions为评测输出；independent_review为独立审查。
