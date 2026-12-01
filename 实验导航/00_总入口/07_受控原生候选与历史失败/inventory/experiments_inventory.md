# 历史实验清单

已识别14个实验与审计主题。审计主题、接口验证和协议修订分别标明，种子数量按运行数记录。

所有历史数据量引用当时的报告和机器记录。封存E2结果本轮未打开，旧eval继续按开发集解释。

## CureWM单任务部署与两步训练接口

completed_engineering_only

发布策略到Control/CureWM各两步全参数短训练

实际数量 {"sampled_episodes": 62, "success": 37, "failure": 25, "training_runs": 2, "updates_per_run": 2, "policy_evaluation_episodes": 6, "fixed_failed_action_probes_per_model": 4}

三模型两初态全部成功，固定失败动作探针修正0/4。恢复分母0。

单任务流水线工程验证，首次单卡Adam OOM与随机初始化无效尝试保留历史日志。

可复用资产 发布权重、动作统计、T5缓存、独立模型和仿真环境、原生运行接口

产物根 `/srv/wam/data/WAMFailureRoutes/legacy_curewm/outputs`

数据或权重 `/srv/wam/data/WAMFailureRoutes/legacy_curewm/models`

原始身份与计数 `{}`

证据

- `/srv/wam/data/WAMFailureRoutes/legacy_curewm/outputs/train_smoke_cure_pretrained/result.json`，SHA-256 `e00d7f81406fdeea6cb929db981240af1e05d2178664fc81cf47f93e0f7e6090`
- `/srv/wam/data/WAMFailureRoutes/legacy_curewm/outputs/train_smoke_control_pretrained/result.json`，SHA-256 `177d8a5a536d06b2cc3bdd9d63d12a5a0698fe5f0d0d4d445e2df6774486bd7d`
- `/srv/wam/data/WAMFailureRoutes/legacy_curewm/outputs/03_before_after/released/results.json`，SHA-256 `30aef7ca6b6582d13733eb66d8e87a8d19df62098a10f43fac90f960f867cdaa`
- `/srv/wam/data/WAMFailureRoutes/legacy_curewm/outputs/model_smoke/result.json`，SHA-256 `2c2f4e8b00434feeb5006b7c908766217399a369000519aff3ddca29c5eab271`
- `/srv/wam/data/WAMFailureRoutes/legacy_curewm/outputs/validation_report.json`，SHA-256 `ef43c72d5491e904c4d63314fe104e717e67aa1afe67a0ca40117e0acc6ba196`
- `/srv/wam/data/WAMFailureRoutes/legacy_curewm/outputs/pilot_validation.json`，SHA-256 `13234988e13d27ddb106a2f1a01b384e4ccaed30f36ac31b5cf2ed1ccb4d41ec`
- `/srv/wam/data/WAMFailureRoutes/legacy_curewm/outputs/cases.jsonl`，SHA-256 `fe499cfb6f6574b80c659d91e20bad35c18258994800cd76c93f49a0fca69087`

缺失项 该主题列出的必需小型证据均存在

## 失败区分三环诊断试点

completed

冻结模型的原生价值、真实未来与条件干预诊断

实际数量 {"trajectories": 62, "configuration_jobs": 450, "seed_calls": 1350, "physical_zero_calls": 75, "reviewed_pngs": 40, "new_model_training_runs": 0}

原基线逐位复现，物理零输入探针最大误差2.5242541390468887e-10。

单任务试点。diagnosis与diagnosis_pilot_frozen为工作区和冻结副本，不能重复计轮次。

可复用资产 对齐合同、任务参数化与冻结接口验证

产物根 `/srv/wam/data/WAMFailureRoutes/legacy_curewm/outputs/diagnosis_pilot_frozen`

数据或权重 `/srv/wam/data/WAMFailureRoutes/legacy_curewm/diagnosis`

原始身份与计数 `{"results.json/status": "executed", "results.json/expected_seed_calls": 1350, "results.json/recorded_seed_calls": 1350, "results.json/successful_seed_calls": 1350}`

证据

- `/srv/wam/data/WAMFailureRoutes/legacy_curewm/outputs/diagnosis_pilot_frozen/acceptance_final.json`，SHA-256 `d29fce5ff8ab680f7d8f6c26b69b3dcdb59328168b8b58d5a67df8cc01f625d8`
- `/srv/wam/data/WAMFailureRoutes/legacy_curewm/outputs/diagnosis_pilot_frozen/E0/results.json`，SHA-256 `21dd2bf83abba7b9c585f2d4019ce079f3a7daec59c8a78fd5245161ec9d56b9`
- `/srv/wam/data/WAMFailureRoutes/legacy_curewm/outputs/diagnosis_pilot_frozen/E1/results.json`，SHA-256 `a994a324cfb0168de9cfd54e1ed22f1b8f6205ff29e0fe13ad5d2e917169534b`
- `/srv/wam/data/WAMFailureRoutes/legacy_curewm/outputs/diagnosis_pilot_frozen/E2/results.json`，SHA-256 `f17b0da1f014701e57410acf808a7a7a6a014fabc860730c0039279eb72b09de`
- `/srv/wam/data/WAMFailureRoutes/legacy_curewm/outputs/diagnosis_pilot_frozen/E3/results.json`，SHA-256 `10514b04c1a2a20015fb1e7b7a3f1a27b98c35a3b64a9e4d5e2c6d856c942e42`

缺失项 该主题列出的必需小型证据均存在

## 六任务受扰动分支采集与协议修订

completed_with_exclusions

六任务六家族五严重度的真实扰动执行与四通道可见性修订

实际数量 {"requested_sources": 60, "eligible_sources": 57, "trajectories": 1767, "nominal": 57, "perturbed": 1710, "failed_perturbed": 952, "train_eval_test_sources": [23, 17, 17], "prefix_max_difference": 0.0}

三源原示范重放失败被排除，四通道1710/1710，部分家族严重度曲线不单调。

构造元数据与结果强相关。952对含历史全部分区，仅为原报告归属数。

可复用资产 原始动作/状态/图像、历史来源和封存关联排除标识

产物根 `/srv/wam/data/WAMFailureRoutes/legacy_curewm/outputs/diagnosis_revision`

数据或权重 `/srv/wam/data/WAMFailureRoutes/legacy_curewm/data/multitask/full`

原始身份与计数 `{"collection_final.json/status": "full_collection_verified"}`

证据

- `/srv/wam/data/WAMFailureRoutes/legacy_curewm/outputs/diagnosis_revision/collection_final.json`，SHA-256 `75866b2577344ab3d440735bb69bbb01871d901390e644e2134607d51a6134cc`
- `/srv/wam/data/WAMFailureRoutes/legacy_curewm/outputs/diagnosis_revision/full_verification.json`，SHA-256 `0526fdf8728a736516bfea9f50990a9ce38a156dcee6d54988764a7df6eed8b9`
- `/srv/wam/data/WAMFailureRoutes/legacy_curewm/outputs/diagnosis_revision/post_acceptance.json`，SHA-256 `898772dd517b343e47da1531a654987a4a4404e4e3a03ac238e8d22bf9cfbf05`
- `/srv/wam/data/WAMFailureRoutes/legacy_curewm/outputs/diagnosis_revision/pipeline.json`，SHA-256 `6e8c3a40b0a818ea98b85e014adc4d7a26a0a02314e824214281608c7de6b50f`

缺失项 该主题列出的必需小型证据均存在

## 六任务冻结模型三环全量诊断

completed_historical

六任务冻结Cosmos全量三环诊断

实际数量 {"sources": 57, "configuration_jobs": 6608, "successful_seed_calls": 19824, "E0_E1_queries": 1904, "E3_E4_stratified_pairs": 200}

E0原生价值AUROC0.506503，E1真实未来AUROC0.560503。

历史正式E2曾执行，其封存结果文件本轮未打开。旧test使用归属于当时实验，不能作为本轮新最终测试。

可复用资产 固定动作条件接口和机器作业账目

产物根 `/srv/wam/data/WAMFailureRoutes/legacy_curewm/outputs/diagnosis_full`

数据或权重 `/srv/wam/data/WAMFailureRoutes/legacy_curewm/diagnosis_full`

原始身份与计数 `{"completion_audit.json/commit": "72f7edc409ed950df9941fd1c229ed92c5808433", "results.json/status": "executed", "results.json/expected_seed_calls": 19824, "results.json/recorded_seed_calls": 19824, "results.json/successful_seed_calls": 19824}`

证据

- `/srv/wam/data/WAMFailureRoutes/legacy_curewm/outputs/diagnosis_full/acceptance_final.json`，SHA-256 `328e880db8f85785a5540371a758830822ac220a5acb4b5ea5339502170228eb`
- `/srv/wam/data/WAMFailureRoutes/legacy_curewm/outputs/diagnosis_full/completion_audit.json`，SHA-256 `90896685b64aa26e4e1b80556496909ab33a9c65034b367346a324d05d027d62`
- `/srv/wam/data/WAMFailureRoutes/legacy_curewm/outputs/diagnosis_full/E0/results.json`，SHA-256 `29d42c44f3fa88e69c408adbde717b34d91dd9be2a8c239cf9994840a75472a2`
- `/srv/wam/data/WAMFailureRoutes/legacy_curewm/outputs/diagnosis_full/E1/results.json`，SHA-256 `3bdd1233c381dbd322d7f9f7c00f41bce2abe4a9c497bfb7ffea49ed5256dd1f`
- `/srv/wam/data/WAMFailureRoutes/legacy_curewm/outputs/diagnosis_full/E2/acceptance.json`，SHA-256 `7d440073a27caae19ec25c70fc25ed3f84907ca1dbbd5a0cc779b2a696c91af7`
- `/srv/wam/data/WAMFailureRoutes/legacy_curewm/outputs/diagnosis_full/E3/results.json`，SHA-256 `44714295c0122e915e6d5b9c3e453aff250fcf871417eb8a0d53318429315217`

缺失项 该主题列出的必需小型证据均存在

## 跨扰动家族与跨任务读出混淆诊断

completed

跨六家族、跨任务和同家族动作拼接的CPU读出诊断

实际数量 {"queries": 1316, "pairs": 658, "train_queries": 756, "eval_queries": 560, "sources": 40, "eval_sources": 17, "cached_seed_artifacts": 3948, "new_generator_training_runs": 0}

全eval动作AUROC0.947347，预测全局视觉0.746110。留家族动作0.785872，视觉0.666943。

旧train/eval探索，条件区间未重拟合模型。

可复用资产 独立分组bootstrap和动作捷径诊断

产物根 `/srv/wam/data/WAMFailureRoutes/legacy_curewm/outputs/readout_transfer`

数据或权重 `/srv/wam/data/WAMFailureRoutes/legacy_curewm/outputs/readout_transfer`

原始身份与计数 `{"results.json/status": "completed"}`

证据

- `/srv/wam/data/WAMFailureRoutes/legacy_curewm/outputs/readout_transfer/verification.json`，SHA-256 `cc9c6de5c622b4645730eb821119bcfa05eb41bfcce2c444b51a287173968205`
- `/srv/wam/data/WAMFailureRoutes/legacy_curewm/outputs/readout_transfer/tests.json`，SHA-256 `d52d2cf0c9044bb3ffc537cf7ce0cb00ea38eeb63efe2bb8ac252f141f227fb6`
- `/srv/wam/data/WAMFailureRoutes/legacy_curewm/outputs/readout_transfer/results.json`，SHA-256 `b69d2e3e8307ce7306a5401810e24c2236c578fec8038c38e3d55be7f86595a1`

缺失项 该主题列出的必需小型证据均存在

## 自然失败闭环探测与重置种子纠正

completed_insufficient_natural_failures

冻结策略自然失败探测及重置种子偏差纠正

实际数量 {"valid_episodes": 57, "valid_queries": 429, "independent_sources": 19, "failures": 0, "invalid_episodes_retained": 57, "invalid_queries": 440, "invalid_fixed_calls_retained": 59, "valid_fixed_calls": 0}

57/57成功，按预设小于5%失败率规则停止。

自然失败不足，失败恢复和失败预测机制缺少有效分母。

可复用资产 双解释器IPC、固定种子重置审计

产物根 `/srv/wam/data/WAMFailureRoutes/legacy_curewm/outputs/closed_loop`

数据或权重 `/srv/wam/data/WAMFailureRoutes/legacy_curewm/data/closed_loop`

原始身份与计数 `{"final_report.json/commit": "62995f8ee388b1f6f3a62053ef5946bb4fe4dc7e", "final_report.json/status": "complete_with_natural_failure_data_insufficient", "reset_seed_audit.json/status": "invalid_probe_not_used_for_decision"}`

证据

- `/srv/wam/data/WAMFailureRoutes/legacy_curewm/outputs/closed_loop/final_report.json`，SHA-256 `addfb734ef786f88cfef786ef1dcabdb81bae5c1608727da4824721942656494`
- `/srv/wam/data/WAMFailureRoutes/legacy_curewm/outputs/closed_loop/reset_seed_audit.json`，SHA-256 `96e2e7dcefd93d04857121fc872342417e962208a4365a3a539af4fffde324a3`
- `/srv/wam/data/WAMFailureRoutes/legacy_curewm/outputs/closed_loop/probe_summary.json`，SHA-256 `ed117b31a72f4287f1693248aba67db20b4140a1a7eed9d73188774c45d54603`
- `/srv/wam/data/WAMFailureRoutes/legacy_curewm/outputs/closed_loop/execution_ledger.json`，SHA-256 `250a16b8658769433bf466bdce360200649cb85b7f2e9d1263194663b95594ad`

缺失项 该主题列出的必需小型证据均存在

## 小型像素生成与动作视觉读出

completed

小型像素生成器与匹配动作/视觉读出，延长2000步到8000步

实际数量 {"main_generator_seeds": 1, "generator_terminal_updates": 8000, "comparison_update": 2000, "engineering_overfit_updates": 300, "certified_unique_scorers": 27, "train_eval_sources": [23, 17], "train_eval_windows": [3347, 2751], "eval_queries": 406}

2000步RGB L1 0.068343，相应复制基线0.077211。执行动作读出远强于单纯未来图像读出。

窗口与评分器种子不增加独立来源，多轮开发eval复用。

可复用资产 像素模型、动作/视觉评分与替换控制工程实现

产物根 `/srv/wam/data/WAMFailureRoutes/pixel_generation_20261108`

数据或权重 `/srv/wam/data/WAMFailureRoutes/pixel_generation_20261108`

原始身份与计数 `{"delivery.json/commit": "f08bb659789fcd1921c1cbe72791fea6e3d19aae", "delivery.json/source_counts": {"train": 23, "eval": 17}, "summary.json/status": "complete", "e3_encoded_step8000.json/status": "complete", "result.json/status": "complete"}`

证据

- `/srv/wam/data/WAMFailureRoutes/pixel_generation_20261108/README.md`，SHA-256 `bad243a6774d4edcc5703ccb8955e09f0345741ec7b3bd842d79f35c40c8051f`
- `/srv/wam/data/WAMFailureRoutes/pixel_generation_20261108/delivery.json`，SHA-256 `fa0125db28c854256dfd16ec9622f5055bd959c960b65fb39a85897f01cc91d3`
- `/srv/wam/data/WAMFailureRoutes/pixel_generation_20261108/summary.json`，SHA-256 `8862740aebee6b0e565d7b07f31ae368a45d2f0ac7e07839751e76d5b34f0879`
- `/srv/wam/data/WAMFailureRoutes/pixel_generation_20261108/e1.json`，SHA-256 `21f894578867dc4165eef1ce3878225e16cd82ac106f9dacc5d9166139fe0da2`
- `/srv/wam/data/WAMFailureRoutes/pixel_generation_20261108/e3_encoded_step8000.json`，SHA-256 `c464f3a12e2604c23cfaafb8e6cae1bf875111b0aaa8a961d9b26131cd642cd5`
- `/srv/wam/data/WAMFailureRoutes/pixel_generation_20261108/training_extension_analysis.json`，SHA-256 `71612775237984a1c9308050942b78c2897e3de29d1966462694f3b0646a199f`
- `/srv/wam/data/WAMFailureRoutes/pixel_generation_20261108/generator_195/result.json`，SHA-256 `60b9335cc98efb9f74c62b27df09ba19305f0d9cb380527a477715b4570849fd`

缺失项 该主题列出的必需小型证据均存在

## 像素残差值域与位移结构对照

completed

A0/A1/B1与梯度/值域辅助A0-fast/A1-raw，五条件三种子

实际数量 {"generator_runs": 15, "updates_per_generator": 8000, "certified_unique_scorers": 96, "train_eval_sources": [23, 17]}

残差/位移结构的方向随条件与评分协议变化，后续路线转向冻结大模型和真实后果。

像素结构改善不能证明真实物理后果判别提升。

可复用资产 完整种子矩阵、训练曲线、匹配辅助对照和CPU导出

产物根 `/srv/wam/data/WAMFailureRoutes/pixel_structure_20261108`

数据或权重 `/srv/wam/data/WAMFailureRoutes/pixel_structure_20261108`

原始身份与计数 `{"delivery.json/code_commit": "f7086b04155565285785ed65db7b3227339dbb11", "delivery.json/status": "complete", "delivery.json/source_counts": {"train": 23, "eval": 17}, "serial_queue.json/status": "scheduled_training_and_scoring_complete"}`

证据

- `/srv/wam/data/WAMFailureRoutes/pixel_structure_20261108/README.md`，SHA-256 `4f6ae7342f3f35efa1ce7aaff76d10bcd322772e6685fabff44cf85d89052954`
- `/srv/wam/data/WAMFailureRoutes/pixel_structure_20261108/delivery.json`，SHA-256 `445b4bd12510fa26c94bdef881d2e302a620da94fa104e3b28570b7edec59bdc`
- `/srv/wam/data/WAMFailureRoutes/pixel_structure_20261108/analysis.json`，SHA-256 `9472742c94e48cab24f7d737b60f9f0a931ad58c24a413b2a7e5d0b1f0d186c9`
- `/srv/wam/data/WAMFailureRoutes/pixel_structure_20261108/auxiliary_decision.json`，SHA-256 `a2494d95bdff925688d4d19ff509cf0b81e9f4c4a238a92668a5c308a636def5`
- `/srv/wam/data/WAMFailureRoutes/pixel_structure_20261108/serial_queue.json`，SHA-256 `614972a2d26ce574a8c6d19ae5c344a02029476766c5d7ecf5a2d0dad7fd738a`

缺失项 该主题列出的必需小型证据均存在

## 冻结Cosmos后果读出结构

completed_negative_structure_result

冻结Cosmos与Wan RGB特征，比较单未来/双未来/匹配差分/动作读出及wrist_tilt留出

实际数量 {"training_runs": 24, "updates_per_run": 2000, "fit_validation_eval_groups": [16, 7, 17], "train_eval_states": [220, 168], "train_eval_candidates": [1941, 1425], "final_train_eval_pairs": [10398, 7108], "eval_mixed_pairs": 3299, "unique_conditions": 3075, "shared_states": 388}

主池双未来68.89%，单未来48.84%，匹配差分67.14%，动作93.16%。

严格同家族同严重度异结果对0，裁剪及冲突排除记录保留，双未来收益不推广到相近动作。

可复用资产 实际DiT动作注入、精度碰撞审计、共享缓存和冻结根检查

产物根 `/srv/wam/data/WAMFailureRoutes/frozen_consequence_20261109`

数据或权重 `/srv/wam/data/WAMFailureRoutes/frozen_consequence_20261109/runs`

原始身份与计数 `{"delivery.json/status": "completed_negative_result", "training_complete.json/status": "passed", "training_complete.json/runs": 24, "pair_audit.json/status": "qualified", "evaluation.json/status": "passed"}`

证据

- `/srv/wam/data/WAMFailureRoutes/frozen_consequence_20261109/report.md`，SHA-256 `7df248538989fd1880518ce572eaad7a3e5e3b4bda79f9ef8fedbea2c1d8cf2a`
- `/srv/wam/data/WAMFailureRoutes/frozen_consequence_20261109/README.md`，SHA-256 `a16f32c376e92b19b07bc9ee4b21434edcdb60cace2195efdba9ee387dcb410a`
- `/srv/wam/data/WAMFailureRoutes/frozen_consequence_20261109/delivery.json`，SHA-256 `8e06568677f7ff3f887da147bdcc345981a28647df861a6cc0b53fc2af9f9233`
- `/srv/wam/data/WAMFailureRoutes/frozen_consequence_20261109/training_complete.json`，SHA-256 `b0b96ea37612a8820a6e9e6513638fdcbec7eafba33daa3581952337aace1953`
- `/srv/wam/data/WAMFailureRoutes/frozen_consequence_20261109/pair_audit.json`，SHA-256 `64fea50dc0d379c3ca4faf3764f47b56aa675b71a1dc134771d644e422d27910`
- `/srv/wam/data/WAMFailureRoutes/frozen_consequence_20261109/evaluation.json`，SHA-256 `34d27b40f1aae86cf076fd03fa6721ffe512ff475150434bed354dadc43841ba`
- `/srv/wam/data/WAMFailureRoutes/frozen_consequence_20261109/independent_review/REVIEW.md`，SHA-256 `d9c133e489385064076795122a204f7256521687f211a8e52bdb8c6f076666d8`

缺失项 该主题列出的必需小型证据均存在

## 冻结DINO与任务局部证据

completed_negative_guidance_result

VAE、DINO普通/任务引导/当前引导与真实未来普通读出

实际数量 {"training_runs": 15, "updates_per_run": 8000, "best_final_evaluations": 30, "fit_validation_eval_groups": [16, 7, 17]}

best异结果准确率VAE59.50%、DINO58.89%、任务57.01%、当前59.13%、真实84.40%。

任务引导未超过普通头，终点过拟合。真实未来增益含旧集合构造影响。

可复用资产 固定DINOv2-vits14、预处理及真实未来特征

产物根 `/srv/wam/data/WAMFailureRoutes/task_local_evidence_20261109`

数据或权重 `/srv/wam/data/WAMFailureRoutes/task_local_evidence_20261109/runs`

原始身份与计数 `{"delivery.json/status": "completed", "delivery.json/formal_runs": 15, "training_complete.json/status": "passed", "training_complete.json/formal_runs": 15, "training_complete.json/steps_per_run": 8000, "evaluation.json/status": "passed"}`

证据

- `/srv/wam/data/WAMFailureRoutes/task_local_evidence_20261109/report.md`，SHA-256 `9803437e7ce1120226bf54110dc0b57dc1cb5808a312298cc73a2ffffda5b5f2`
- `/srv/wam/data/WAMFailureRoutes/task_local_evidence_20261109/README.md`，SHA-256 `ea461658de3a4c2f8b9864922f29b7870c3376928be9a9366118b5a6df37888a`
- `/srv/wam/data/WAMFailureRoutes/task_local_evidence_20261109/delivery.json`，SHA-256 `65d68b9c53e864e0cb3142787fa4009bd1a1003fb3873806882e269324ad9467`
- `/srv/wam/data/WAMFailureRoutes/task_local_evidence_20261109/training_complete.json`，SHA-256 `4f238296066be86fd19f5cd74cc0dbe2acd866382922dbda6ba30f97f9acf57c`
- `/srv/wam/data/WAMFailureRoutes/task_local_evidence_20261109/evaluation.json`，SHA-256 `0335463db6866b63a5cb452e977107006648702e4daa8619e517471f144b6bf9`
- `/srv/wam/data/WAMFailureRoutes/task_local_evidence_20261109/independent_review/REVIEW.md`，SHA-256 `5f4d1cc3ba59506615106baf8edbddf3a3d52cabd08d4699025fc7569cda1286`

缺失项 该主题列出的必需小型证据均存在

## 参考动作后果生成适配

completed_closed_loop_gate_failed

普通/参考差分结构×基本/干预监督，三生成器种子

实际数量 {"generator_runs": 12, "updates_per_generator": 2000, "matched_readout_runs": 39, "eval_candidates": 1425, "eval_pairs": 7108, "eval_mixed_pairs": 3299, "closed_loop_episodes": 0}

固定读出差分+干预减普通+干预+5.707pp，DINO后果差异MSE差分2.653832、普通2.174486、冻结2.032852。

DINO改善门槛未过。后端不对齐中断尝试单列，旧配套DINO特征已清理。

可复用资产 531万参数普通适配实现、自由生成与独立指标复算

产物根 `/srv/wam/data/WAMFailureRoutes/action_consequence_generation_20261110`

数据或权重 `/srv/wam/data/WAMFailureRoutes/action_consequence_generation_20261110/runs`

原始身份与计数 `{"delivery.json/status": "completed", "training_acceptance.json/status": "passed", "closed_loop_status.json/status": "not_executed_gate_not_triggered", "evaluation.json/status": "passed"}`

证据

- `/srv/wam/data/WAMFailureRoutes/action_consequence_generation_20261110/report.md`，SHA-256 `86fba43474ae358b4332b085e8cbfc06d3e5fab5dbee356664f514866be4e3e9`
- `/srv/wam/data/WAMFailureRoutes/action_consequence_generation_20261110/README.md`，SHA-256 `0ad0ecea146d2d8243babad05ee8cdb0257db58f3500f875115f64c2bc85e5d5`
- `/srv/wam/data/WAMFailureRoutes/action_consequence_generation_20261110/delivery.json`，SHA-256 `879d6db43ca331bb487665d469a34b8f7d14c555c8f22f4884f00fc37dc2b523`
- `/srv/wam/data/WAMFailureRoutes/action_consequence_generation_20261110/training_matrix.json`，SHA-256 `d30112d318c63c3c6e59fb1e7bdfa7e1201c1d1e0b3313708c86eb7aa02bf917`
- `/srv/wam/data/WAMFailureRoutes/action_consequence_generation_20261110/training_acceptance.json`，SHA-256 `839909286d1094c5e31af533fd06fd583510a8386d82788abf536c044c9ebeb7`
- `/srv/wam/data/WAMFailureRoutes/action_consequence_generation_20261110/closed_loop_status.json`，SHA-256 `a36cc62af2752a644f1b57379f8bcce028d1c0caec62b6242295cf8e7fa6343e`
- `/srv/wam/data/WAMFailureRoutes/action_consequence_generation_20261110/evaluation.json`，SHA-256 `eabb163d638aeeec7b71fde807eb920f2fcac5a69508de95df54a1f17bafe466`

缺失项 该主题列出的必需小型证据均存在

## 生成收益离线增量复核

completed_with_missing_features

已有评分与特征的CPU增量、动作痕迹和融合审计

实际数量 {"eval_groups": 17, "eval_candidates": 1425, "eval_pairs": 7108, "eval_mixed_pairs": 3299, "missing_adapted_feature_arrays": 12, "fixed_score_files": 78, "matched_score_files": 39, "new_generator_training_runs": 0}

固定读出差分+干预减冻结+1.662pp，区间含0。真实未来组合选择增量−0.364pp。

缺少适配后特征阻止C项回归，eval内交叉拟合不能成为独立最终测试。

可复用资产 评分身份映射、分组区间与缺失资产证据

产物根 `/srv/wam/data/WAMFailureRoutes/offline_audit_20261112`

数据或权重 `/srv/wam/data/WAMFailureRoutes/action_consequence_generation_20261110/scores`

原始身份与计数 `{"delivery.json/commit": "d9c1b1f88387fbec39f1cb93fe12d22cb7bd5056", "delivery.json/status": "completed_with_declared_missing_artifacts", "audit.json/status": "completed_with_missing_feature_analyses", "independent_recompute.json/status": "passed"}`

证据

- `/srv/wam/data/WAMFailureRoutes/offline_audit_20261112/report.md`，SHA-256 `a5ad071096bc296cefb5d58aff24133fb0eff7f954baf8433c9991dabf3e96b7`
- `/srv/wam/data/WAMFailureRoutes/offline_audit_20261112/delivery.json`，SHA-256 `882abf367c37bf59a08fb7d2a53411149c15c0e338b6cb97b2f9c00de5628bbe`
- `/srv/wam/data/WAMFailureRoutes/offline_audit_20261112/audit.json`，SHA-256 `e24e612939acc6f11c968e155140beef5d090c246bd9c29617d391303349a981`
- `/srv/wam/data/WAMFailureRoutes/offline_audit_20261112/inventory.json`，SHA-256 `6d7796f8e6c3476147f9369779c635e176dfc0eb581f983291d84336c420a92d`
- `/srv/wam/data/WAMFailureRoutes/offline_audit_20261112/independent_recompute.json`，SHA-256 `be2c1354624dae7aaea1082e1a6f45dc4f952bc3fd2163951d2bd194339f2b9c`

缺失项 该主题列出的必需小型证据均存在

## 构造元数据捷径与可识别性修订审计

completed_revised_audit

修正候选级/配对级索引并审计元数据捷径与难分配对

实际数量 {"eval_groups": 17, "eval_candidates": 1425, "eval_mixed_pairs": 3299, "metadata_ambiguous_pairs": 295, "same_state_same_family_same_severity_mixed_pairs": 0, "new_training_runs": 0, "new_sampled_branches": 0}

元数据96.15%，train迁移95.03%。295难分对真实79.10%、动作82.71%、冻结59.72%。

修订版撤回真实未来增益全部源自扰动类型的旧解释。动作选择增量未建立。

可复用资产 修订统计口径与受控采集规格

产物根 `/srv/wam/data/WAMFailureRoutes/identifiability_audit_20261114`

数据或权重 `/srv/wam/data/WAMFailureRoutes/identifiability_audit_20261114`

原始身份与计数 `{}`

证据

- `/srv/wam/data/WAMFailureRoutes/identifiability_audit_20261114/REVIEW.md`，SHA-256 `e9f55846f0d88fea81a23aa0d13f343fb948d04b797e802179a9e7b795b1f27c`
- `/srv/wam/data/WAMFailureRoutes/identifiability_audit_20261114/identifiability_audit.json`，SHA-256 `306946639d300465d15cb7bf8efd990b7f7c4802b9e06fc8e3de720bab4a2743`
- `/srv/wam/data/WAMFailureRoutes/identifiability_audit_20261114/identifiability_audit.py`，SHA-256 `b16864b5ccc030b2c1990d65d55bf0be357fdb84fcf3cff7e5663fbe4c0af768`

缺失项 该主题列出的必需小型证据均存在

## FACT发布模型原生接口

completed_native_interface_only

FACT RoboTwin双臂14维原生动作与指定动作未来接口

实际数量 {"native_scenarios": 1, "native_proposal_checks": 1, "new_training_runs": 0, "LIBERO_execution_episodes": 0}

原生接口、重复生成和指定动作注入核验完成，失败AUROC缺少执行标签。

原生机器人形态与本轮7维任务不同，接口检查不能充当效果基线。

可复用资产 只保留历史接口与资产审计参考

产物根 `/srv/wam/data/WAMFailureRoutes/fact`

数据或权重 `/srv/wam/data/WAMFailureRoutes/fact/checkpoint`

原始身份与计数 `{"fact.json/code_commit": "5b299a2059f00c043fedc5c9dd17bf43fa14cbec", "fact.json/status": "CPU_source_and_asset_audit_complete", "inference.json/status": "native_interface_verified", "assets.json/status": "ready"}`

证据

- `/srv/wam/data/WAMFailureRoutes/fact/README.md`，SHA-256 `f29a9ead89c6ca6fe95a9d1aab53aae3da574eaa53fbbb65ea7019167c72edb3`
- `/srv/wam/data/WAMFailureRoutes/fact/fact.json`，SHA-256 `4d5f6709c960e1f4860f0b718c256f464ff534516c2e70663e7e4b0ef5e05b2b`
- `/srv/wam/data/WAMFailureRoutes/fact/inference.json`，SHA-256 `44865799ca80ae272ffb35f20c005f40df9d823b0e6d0f17ddd1e1a169bebe5c`
- `/srv/wam/data/WAMFailureRoutes/fact/assets.json`，SHA-256 `77b780ba1a85db521312c427542313520ff4957a13a7327d9d84f6ca097697b7`
- `/srv/wam/data/WAMFailureRoutes/fact/scenario.json`，SHA-256 `141ed0f5c456601cba6538edfdb72420163dd6114200d59adff8f7a333b35cb5`

缺失项 该主题列出的必需小型证据均存在

## 仅设计未执行

2026-11-15受控分支采集、普通适配与后续机器人执行方案原始execution_authorized为false。本轮单独授权覆盖采集与工程验收。后续读出训练、生成器适配和最终任务成功率验证留待以后。

## 保留结论

- 原集合存在强构造元数据捷径
- 同状态同家族同严重度异结果对为零
- 修订后真实未来仍有判别信号，动作选择增量尚未确立
- 旧差分结构收益不足以证明后果更准确
