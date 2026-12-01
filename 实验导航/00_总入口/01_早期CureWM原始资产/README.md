# 早期 CureWM 探索和共享原始资产

这是迁移后保留的历史实验与数据根。日期不从迁移时间推断，各子目录状态以其日志和交付记录为准。

|目录|用途|
|---|---|
|models/|已有LIBERO等模型与tokenizer权重，后续轮次继续引用|
|data/|真实演示和执行轨迹，包括multitask、training_rollouts、closed_loop等历史采集|
|outputs/|历史生成预览、训练Smoke、诊断、读出迁移、闭环和重放产物|
|diagnosis_full/|历史完整诊断latent缓存|

outputs中的01_success、02_counterfactual、03_before_after为早期预览；train_smoke_*与model_smoke为工程Smoke；diagnosis*为历史诊断；readout_transfer为读出迁移；replay_failures为失败重放；closed_loop*为历史闭环尝试及reset seed偏差相关产物。目录名只描述主题，完成状态需读取各自记录。后续冻结Cosmos和参考动作生成实验位于同级日期目录。

真实数据和模型跨轮复用。正式test相关数据继续保持原访问限制。
