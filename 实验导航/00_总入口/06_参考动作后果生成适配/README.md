# 2026-11-10 参考动作后果生成适配，11月12日交付

入口为 report.md、delivery.json、evaluation.json、training_acceptance.json和independent_main_recompute.json。
四条件各生成器seed195／196／197，每次2000步。39次配套读出已完成。test封存；闭环门槛未触发，实际episode为0。

|条件目录名|结构与监督|
|---|---|
|ordinary_action_base|普通动作适配＋基本生成损失|
|ordinary_action_base_effect|普通动作适配＋基本生成损失＋干预监督|
|reference_consequence_base|参考动作后果差分结构＋基本生成损失|
|reference_consequence_base_effect|参考动作后果差分结构＋基本生成损失＋干预监督|

主比较为上表最后一项减第二项。所有条件共用参考信息。

|子目录|用途|
|---|---|
|runs/条件/生成器seed/|新增适配器best.pt、final.pt、恢复状态和训练日志|
|predictions/条件/生成器seed/best或final/|生成RGB和latent的压缩HDF5、生成完成记录|
|readouts/条件/生成器seed/评分器seed/|各best生成器的配套读出，frozen_Cosmos为发布权重参照|
|scores/fixed/|上一轮真实未来普通头冻结评分|
|scores/matched/|按输出条件训练的配套普通头评分|
|mechanism/|成对变化、RGB和DINO机制指标|
|references/|每个状态共享的冻结参考动作与参考信息|
|targets/|真实t+16的VAE目标|
|interrupted_backend_unaligned/|后端对齐修复前中断尝试，未计入正式12次|
|literature/|所用论文版本与来源|

fixed_example_*.png为事前固定实例，training_curves.png为训练和验证曲线。跨种子网格、任务和裁剪分层见evaluation.json。
