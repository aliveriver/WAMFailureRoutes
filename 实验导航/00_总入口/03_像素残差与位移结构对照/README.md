# 2026-11-08 像素残差值域与位移结构对照

报告结果以 analysis.json 和 delivery.json 为准。每个条件的seed为生成器训练种子，训练终点8000步。历史代号对应如下。

|旧代号|结构|
|---|---|
|A0|current + 0.5*tanh(z)，变化幅度上限0.5|
|A1|current + tanh(0.5*z)，扩大变化范围并匹配初始斜率|
|B1|二维反向位移＋A1补全＋学习融合|
|A0_fast|current + 0.5*tanh(2*z)，梯度尺度辅助对照|
|A1_raw|current + tanh(z)，梯度尺度辅助对照|

输出均按原实现clamp到[0,1]，B1使用融合。中文条件链接见 ../实验导航/03_20261108_像素残差值域与位移结构对照/。
各run包含rgb生成缓存、scores读出训练以及权重与检查记录。training_inputs为共享输入，engineering_historical_reference为工程历史参照。
