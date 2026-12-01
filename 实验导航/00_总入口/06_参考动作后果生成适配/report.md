# 参考动作后果差分生成研究

更新于 2026-11-12T07:18:29.684909+08:00。交付状态为 `completed`。正式生成训练完成 12/12，配套读出完成 39/39。

本轮检验固定数据下，参考动作后果差分结构是否在相同监督下超过普通动作适配。主比较固定为含干预效果监督的差分结构减普通适配。正式 test 保持封存，eval 是重复使用的开发集。整段 episode 成败和 t+16 观测的时间范围不同。

## 协议与实际实现

协议见仓库 generation_protocol.yaml 和 GENERATION_PROTOCOL.md，数据预检见 preflight.json。fit／内部验证／eval 的关联组为16／7／17，候选为1325／616／1425，eval为7108对、其中3299对异结果，固定相近634对、其中241对异结果。既有精度排除、裁剪及同条件冲突均保留记录。

两个适配器在28块DiT的最后两块之后，只向未来图像token写入残差，使用真实14×14网格、相机编码与cross-attention。当前及参考信息来自冻结模型的视频潜变量，两种结构获得同一输入。普通结构直接修正，差分结构共享后果模块并显式相减。原策略动作路径按实际条件mask禁用新增模块。RGB通过原VAE真实解码后进入冻结DINOv2。

运行时实际scaling为rectified_flow。基本监督使用官方denoise还原的x0和对应sigma权重。官方inference配置重建SDE后改变训练采样默认值，本轮基本损失恢复源码LIBERO的70%对数正态＋30%uniform训练分布和实际视频噪声倍率3。推理及干预端保留sigma_max=80、sigma_min=4。真实目标用官方33帧序列整段VAE编码，替换未来两相机的四次复制帧，并按视频位置归一化。

参考生成固定policy seed195和五步，未来seed195和一步。同状态共享参考。候选／参考／动作差使用同一归一化坐标。基本损失使用带噪真实目标，干预损失使用共同纯噪声端点及两份可微x0差异。二者路径分开，干预输入没有真实未来。lambda固定0.1。

## 工程验证

Smoke状态为 `passed`，详见smoke.json。所有失败尝试保留原日志。

|结构|参数|四对真实更新秒|峰值allocated GiB|RGB平均绝对变化，0–255|
|---|---|---|---|---|
|ordinary|5308416|8.072|7.585|1.0522|
|difference|5308416|4.286|7.585|0.6623|

首次四对计时包含不同程度的缓存构建，不能直接据此比较结构速度。正式日志按条件记录真实更新耗时。参数匹配没有消除差分结构共享模块重复调用的计算差异。

Smoke确认初始化恢复原输出、动作生成不变、内部动作参数获得梯度和实际更新、冻结参数无梯度且版本未变、真实RGB可重复改变、对手交替调用不影响本候选、相等动作的显式差分为零，以及恢复后的下一optimizer update逐张量一致。干预两预测梯度均非零且符号相反。这些是工程检查，不能解释为泛化收益。

新推理入口与原官方／历史RGB缓存的对照状态为 `passed`。含评测生成和DINO缓存数值复验的fit抽查状态为 `passed`。干预与基本损失的fit参数梯度量级记录状态为 `passed`，数值见loss_gradient_scale.json。实际依赖清单包含 190 个distribution，见environment.json。新增存储约 22.530 GiB。

## 正式生成训练

|条件|seed|状态|已记录更新|预算|
|---|---|---|---|---|
|ordinary_action_base|195|completed|2000|2000|
|ordinary_action_base|196|completed|2000|2000|
|ordinary_action_base|197|completed|2000|2000|
|ordinary_action_base_effect|195|completed|2000|2000|
|ordinary_action_base_effect|196|completed|2000|2000|
|ordinary_action_base_effect|197|completed|2000|2000|
|reference_consequence_base|195|completed|2000|2000|
|reference_consequence_base|196|completed|2000|2000|
|reference_consequence_base|197|completed|2000|2000|
|reference_consequence_base_effect|195|completed|2000|2000|
|reference_consequence_base_effect|196|completed|2000|2000|
|reference_consequence_base_effect|197|completed|2000|2000|

![训练和完整自由生成验证](training_curves.png)

## 离线研究结果

固定读出为主，配套读出检查生成域差异。完整3×3种子网格和任务／裁剪／相近分层见evaluation.json。以下区间按association_group配对bootstrap2000次，条件于本轮训练种子。

|工具与比较|准确率差，百分点|关联组95%区间，百分点|
|---|---|---|
|fixed/reference_consequence_base_effect_minus_ordinary_action_base_effect/best/full/mixed_accuracy|5.707|[1.849, 10.098]|
|fixed/reference_consequence_base_minus_ordinary_action_base/best/full/mixed_accuracy|9.966|[6.156, 14.068]|
|fixed/ordinary_action_base_effect_minus_ordinary_action_base/best/full/mixed_accuracy|3.139|[-0.794, 6.810]|
|fixed/reference_consequence_base_effect_minus_reference_consequence_base/best/full/mixed_accuracy|-1.120|[-3.311, 1.371]|
|fixed/ordinary_action_base_minus_frozen_Cosmos/best/full/mixed_accuracy|-7.184|[-13.384, -1.799]|
|matched/reference_consequence_base_effect_minus_ordinary_action_base_effect/best/full/mixed_accuracy|17.675|[13.377, 21.898]|
|matched/reference_consequence_base_minus_ordinary_action_base/best/full/mixed_accuracy|19.625|[15.800, 23.330]|
|matched/ordinary_action_base_effect_minus_ordinary_action_base/best/full/mixed_accuracy|1.674|[-0.410, 3.849]|
|matched/reference_consequence_base_effect_minus_reference_consequence_base/best/full/mixed_accuracy|-0.276|[-1.368, 0.859]|
|matched/ordinary_action_base_minus_frozen_Cosmos/best/full/mixed_accuracy|5.872|[1.285, 11.242]|

主机制指标的条件均值及区间见evaluation.json的mechanism_main。DINO成对差异误差衡量变化与真实变化的接近程度，视觉变化幅度或RGB L1本身不足以回答失败区分是否改善。成败候选误差及方向有效数量见mechanism目录。

独立主比较区间复算状态为 `passed`。

### 各条件的统一读出结果

|读出|条件|选点|完整异结果选择准确率 %|候选 AUROC|固定相近选择准确率 %|
|---|---|---|---|---|---|
|fixed|frozen_Cosmos|best|60.417|0.57103|51.660|
|fixed|ordinary_action_base|best|53.233|0.53909|56.316|
|fixed|ordinary_action_base_effect|best|56.372|0.54770|56.362|
|fixed|reference_consequence_base|best|63.199|0.60406|57.653|
|fixed|reference_consequence_base_effect|best|62.079|0.60346|58.137|
|fixed|frozen_Cosmos|final|60.417|0.57103|51.660|
|fixed|ordinary_action_base|final|54.496|0.53684|58.967|
|fixed|ordinary_action_base_effect|final|55.906|0.54325|53.781|
|fixed|reference_consequence_base|final|63.199|0.60406|57.653|
|fixed|reference_consequence_base_effect|final|62.079|0.60346|58.137|
|matched|frozen_Cosmos|best|54.916|0.57961|53.873|
|matched|ordinary_action_base|best|60.788|0.58488|51.060|
|matched|ordinary_action_base_effect|best|62.462|0.61451|52.397|
|matched|reference_consequence_base|best|80.413|0.74559|70.470|
|matched|reference_consequence_base_effect|best|80.137|0.73429|73.490|

### 主比较的种子波动

|读出|生成器 seed|差分结构减普通适配，百分点|
|---|---|---|
|fixed|195|7.856|
|fixed|196|9.321|
|fixed|197|-0.056|
|matched|195|24.361|
|matched|196|20.092|
|matched|197|8.573|

### 主机制指标

|条件与选点|DINO 空间成对差异 MSE|关联组95%区间|
|---|---|---|
|frozen_Cosmos/best|2.032852|[1.962299, 2.110609]|
|ordinary_action_base/best|2.156217|[2.066142, 2.218068]|
|ordinary_action_base/final|2.201758|[2.113151, 2.266492]|
|ordinary_action_base_effect/best|2.174486|[2.097256, 2.263170]|
|ordinary_action_base_effect/final|2.217619|[2.138100, 2.306351]|
|reference_consequence_base/best|2.644312|[2.533124, 2.747194]|
|reference_consequence_base/final|2.644312|[2.533124, 2.747194]|
|reference_consequence_base_effect/best|2.653832|[2.545539, 2.773335]|
|reference_consequence_base_effect/final|2.653832|[2.545539, 2.773335]|

完整3×3组合、评分器种子均值、各任务及裁剪分层保存在evaluation.json。各种子组合共用同一eval集合，区间按关联组重采样，九个组合没有作为九份独立数据处理。

### 闭环启动检查

|冻结条件|是否满足|
|---|---|
|full_gain_at_least_two_points|True|
|full_CI_lower_positive|True|
|at_least_two_seeds_positive|True|
|fixed_near_nonnegative|True|
|DINO_pair_error_decreases|False|
|no_reliable_matched_reversal|True|

![预先固定实例 fixed_example_0](fixed_example_0.png)

![预先固定实例 fixed_example_1](fixed_example_1.png)

![预先固定实例 fixed_example_2](fixed_example_2.png)

![预先固定实例 fixed_example_3](fixed_example_3.png)

![预先固定实例 fixed_example_4](fixed_example_4.png)

![预先固定实例 fixed_example_5](fixed_example_5.png)

## 闭环

当前状态为 `not_executed_gate_not_triggered`，实际episode数为0。预先固定的六任务60个seed见closed_loop_manifest.json。离线选择准确率没有被写作闭环成功率。

## 定位与限制

WorldSync v2第3.4.3节已经研究共同噪声端点的干预效果监督。本轮只移植监督思想，使用当前Cosmos的实际x0还原，不声称完整复现。Delta-JEPA只提供变化关系启发，本轮没有加入动作重建损失。CureWM公开版本记录于literature/sources.json，本地历史两步Smoke不充当论文规模基线。

固定真实未来读出器可能受生成域差异影响，配套普通读出使用相同结构和统一超参数。严格同家族同严重程度配对仍为零，动作捷径未被排除。已有强动作基线使用原始执行动作的fit归一化，生成模型动作经历官方min–max裁剪，输入处理差异必须保留解释。无独立最终test结论、实机结果或FACT迁移结论。

## 复现入口

在服务器仓库内以uv管理的已有model环境运行，GPU入口先检查nvidia-smi，再显式设置CUDA_VISIBLE_DEVICES。对应命令依次为generation_train.py preflight、generation_train.py smoke、generation_pipeline.py train、generation_pipeline.py evaluate和generation_verify.py recompute。generation_infer.py接收既有candidate ID及可选adapter checkpoint，输出真实两相机PNG和未来潜变量。训练断点仅保存新增模块与必要optimizer状态。

训练日志、权重重载验证和实际重跑范围分别记录。尚未完成的条目见delivery.json，不将中断或计划任务计入完成次数。
