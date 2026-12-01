# 2026-11-09 DINOv2 与任务局部证据读出

入口为 report.md、delivery.json、independent_review/REVIEW.md。15次读出训练，每次8000步；按完整内部验证选best。

|runs中的结构|含义|
|---|---|
|vae_dual|冻结VAE表示的普通双未来读出|
|dino_dual|冻结DINOv2预测未来的普通双未来读出|
|dino_task_local|任务引导局部聚合|
|dino_current_local|当前图像引导局部聚合|
|dino_real_dual|真实t+16未来的普通头，后续生成轮次固定读出工具|

结构下195／196／197是评分器训练seed。assets为DINOv2资产，current.npy／predicted.npy／real.npy为共享冻结特征，scores为分数，engineering_restart为工程修订的历史记录。
