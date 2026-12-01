# LIBERO-Spatial 20261116 最终阶段报告

当前状态为 `PILOT_BLOCKED`。

完整 20 组 pilot 已完成，服务器数据根保留 536 个已提交 HDF5 候选文件。独立复算覆盖全部提交记录，得到 536 个候选、134 个完整四候选状态、804 个无序候选对、13 个异结果配对和 3 个异结果来源组。工程验收通过，pilot 固定门槛要求至少 50 个异结果配对和 8 个异结果来源组，因此 pilot gate 失败，Full 80 组采集保持锁定，未启动 Full 进程。

全部候选均到达 220 步上限，未出现真实环境终止。失败候选保留在 raw 和 commit 清单中。修正后的读取 schema 已通过全部 536 个 HDF5 的审计，`model_input/proprio`、`truth/proprio` 和 `truth/t_plus_16/proprio` 均为 9 维 float64。冻结 schema 原文件继续保留并绑定到采集身份，修正文件只用于读取已提交数据。

数据根当前正式数据占用约 5.978 GiB。存储策略上限为 128 GiB，预留空间为 30 GiB，按 pilot 实测均值估算 4,160 个候选的原始数据约 46.398 GiB。没有训练、optimizer update、DINO 特征审计或 Full 采集。

服务器原始数据路径为 `/srv/wam/data/WAMFailureRoutes/libero_spatial_action_consequence_20261116/raw`。本地交付目录为 `LOCAL_WORKSPACE/outputs/libero_spatial_action_consequence_20261116`。本地不复制服务器 raw 原始 HDF5，交付包排除 `raw`、`cache`、`features` 和 `tmp`，保留协议、manifest、QA、日志、预览、目录索引和复现材料。

最终独立复算证据为 `qa/independent_recount.json`，schema 审计证据为 `qa/schema_actual_audit.json`，Full 锁证据为 `qa/full_collection_lock.json`。正式 test 保持封存。
