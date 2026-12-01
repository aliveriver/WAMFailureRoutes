# 动作后果差分生成结果的离线复核

**B 不能排除。现有结果无法排除差分结构主要避免了普通适配退化。C 尚无法判定，适配后 DINO 特征已被清理，动作可回归性比较缺失。A 未达到预设门槛。**

复核对象为 action_consequence_generation_20261110，研究结论提交cf4d07f。全部分析仅用已有缓存、分数与日志，CPU执行。eval为多轮使用的开发集合，含17关联组、1425候选、7108对和3299异结果对。test保持封存。

## 产物核对与计算协议

逐文件存在性、形状、候选与配对白名单见inventory.json。固定评分78个文件、配套评分39个文件、动作读出三个seed和真实未来读出三个seed均覆盖eval。12份best RGB/latent缓存实际覆盖3366候选，含1325个fit候选。12份适配后features.npy均不存在。真实未来DINO按3366候选索引，冻结预测按3075条件索引，经既有映射选eval。

2a真实／冻结DINO及归一化动作均已有fit产物，因此使用16个fit关联组拟合、fit内部留一组选择岭系数，在eval报告。适配条件因特征缺失标为未计算。3缺少fit动作／视觉读出logit，因此使用eval内17组留一组交叉拟合，每个候选仅由其关联组之外的数据拟合后评分。2b只计算已有分数。

所有区间使用同一association_group抽样，2000次、seed195。第1项每个模型先算各网格单元指标，再平均9个生成器×评分器组合与冻结模型3个评分器组合，最后相减。第3项按要求先平均logit再做组合。交叉拟合预测的bootstrap固定已拟合参数，区间条件于本轮模型及校准拟合，不重拟合2000次。

动作读出使用fit z-score执行动作，Cosmos使用min–max裁剪动作；保留两种输入处理。2a目标是官方min–max裁剪坐标下第二候选减第一候选的16×7动作差，两个相机分别平均池化空间patch后拼接为768维，保留相机区别。岭输入标准化仅用拟合组，含截距，alpha网格为0.01/0.1/1/10/100/1000，内部组MSE等权，平局取先列的alpha。R²为112维均匀平均，零方差维度按sklearn force_finite规则。

逻辑回归输入在每个训练折内标准化，使用固定C=1e6的微弱L2数值正则，不调参。D校准拟合截距和一个系数，D+G拟合截距和两个系数。候选成功为目标，组合后的候选logit差用于配对选择。

## 1. 相对冻结 Cosmos

下表选择准确率差单位为百分点，AUROC差单位为原始AUROC。方括号为95%关联组区间。

|读出|子集|比较条件减冻结Cosmos|选择准确率差|AUROC差|异结果对/候选|
|---|---|---|---|---|---|
|fixed|full|reference_consequence_base_effect|1.662 [-5.469, 8.689]|0.032 [-0.005, 0.070]|3299/1425|
|fixed|full|reference_consequence_base|2.782 [-3.510, 8.755]|0.033 [-0.000, 0.070]|3299/1425|
|fixed|full|ordinary_action_base_effect|-4.045 [-9.971, 1.781]|-0.023 [-0.055, 0.009]|3299/1425|
|fixed|fixed_near|reference_consequence_base_effect|6.478 [-5.352, 19.955]|-0.014 [-0.094, 0.087]|241/354|
|fixed|fixed_near|reference_consequence_base|5.994 [-6.598, 19.953]|-0.015 [-0.097, 0.090]|241/354|
|fixed|fixed_near|ordinary_action_base_effect|4.703 [-2.582, 12.814]|-0.002 [-0.107, 0.098]|241/354|
|fixed|unclipped|reference_consequence_base_effect|2.568 [-5.648, 12.135]|0.036 [0.017, 0.056]|1917/1060|
|fixed|unclipped|reference_consequence_base|3.744 [-3.494, 11.707]|0.045 [0.028, 0.063]|1917/1060|
|fixed|unclipped|ordinary_action_base_effect|-6.976 [-14.522, 1.327]|-0.043 [-0.067, -0.019]|1917/1060|
|fixed|clipped|reference_consequence_base_effect|0.406 [-6.462, 6.613]|0.031 [-0.083, 0.146]|1382/365|
|fixed|clipped|reference_consequence_base|1.447 [-5.934, 7.524]|0.008 [-0.113, 0.128]|1382/365|
|fixed|clipped|ordinary_action_base_effect|0.020 [-6.866, 5.315]|0.034 [-0.055, 0.132]|1382/365|
|matched|full|reference_consequence_base_effect|25.221 [20.750, 30.252]|0.155 [0.117, 0.187]|3299/1425|
|matched|full|reference_consequence_base|25.498 [21.199, 30.356]|0.166 [0.130, 0.199]|3299/1425|
|matched|full|ordinary_action_base_effect|7.546 [2.410, 13.429]|0.035 [-0.003, 0.071]|3299/1425|
|matched|fixed_near|reference_consequence_base_effect|19.617 [9.492, 28.865]|0.062 [-0.039, 0.172]|241/354|
|matched|fixed_near|reference_consequence_base|16.598 [7.827, 25.491]|0.071 [-0.021, 0.180]|241/354|
|matched|fixed_near|ordinary_action_base_effect|-1.475 [-10.878, 6.904]|0.031 [-0.022, 0.095]|241/354|
|matched|unclipped|reference_consequence_base_effect|30.928 [27.040, 35.293]|0.193 [0.153, 0.227]|1917/1060|
|matched|unclipped|reference_consequence_base|31.305 [27.567, 35.270]|0.199 [0.164, 0.232]|1917/1060|
|matched|unclipped|ordinary_action_base_effect|9.703 [4.114, 15.485]|0.041 [0.002, 0.077]|1917/1060|
|matched|clipped|reference_consequence_base_effect|17.306 [10.321, 24.772]|-0.012 [-0.111, 0.063]|1382/365|
|matched|clipped|reference_consequence_base|17.443 [10.535, 24.609]|0.012 [-0.078, 0.077]|1382/365|
|matched|clipped|ordinary_action_base_effect|4.555 [-2.433, 12.310]|0.001 [-0.079, 0.076]|1382/365|

|原生Cosmos价值参照子集|选择准确率 %|AUROC|
|---|---|---|
|full|66.535|0.562|
|fixed_near|19.502|0.428|
|unclipped|73.970|0.595|
|clipped|56.223|0.446|

主方法减冻结模型为1.662 [-5.469, 8.689]个百分点，区间包含0，按规则不能排除只是避免退化。含干预监督的普通适配相对冻结模型的区间也包含0，因此B是相容解释，尚不能被认定为唯一原因。原生价值与RGB读出输入、标度不同，仅作参照。

## 2. 动作痕迹

### 2a 动作可回归性

|条件|拟合与报告|R²及95%区间|alpha|
|---|---|---|---|
|ordinary_action_base/195|产物缺失，未计算|—|—|
|ordinary_action_base/196|产物缺失，未计算|—|—|
|ordinary_action_base/197|产物缺失，未计算|—|—|
|ordinary_action_base_effect/195|产物缺失，未计算|—|—|
|ordinary_action_base_effect/196|产物缺失，未计算|—|—|
|ordinary_action_base_effect/197|产物缺失，未计算|—|—|
|reference_consequence_base/195|产物缺失，未计算|—|—|
|reference_consequence_base/196|产物缺失，未计算|—|—|
|reference_consequence_base/197|产物缺失，未计算|—|—|
|reference_consequence_base_effect/195|产物缺失，未计算|—|—|
|reference_consequence_base_effect/196|产物缺失，未计算|—|—|
|reference_consequence_base_effect/197|产物缺失，未计算|—|—|
|real_future|fit16组内部交叉验证，eval报告|0.317 [0.179, 0.377]|1000|
|frozen_Cosmos|fit16组内部交叉验证，eval报告|-0.076 [-0.247, -0.029]|1000|

真实与冻结参照使用6846个fit配对拟合，7108个eval配对报告。缺少适配后的DINO特征，无法比较差分结构和普通适配R²，C的预设联合标准无法满足或否定。

### 2b 与动作读出的一致性

|读出/条件|符号一致率 %|Spearman均值|动作判对组准确率 %|动作判错组准确率 %|判错组对数|
|---|---|---|---|---|---|
|fixed/ordinary_action_base|52.481|0.024|53.120 [49.017, 56.729]|55.212 [47.012, 66.493]|178|
|fixed/ordinary_action_base_effect|55.461|0.094|56.335 [51.979, 61.068]|57.022 [40.341, 68.794]|178|
|fixed/reference_consequence_base|63.282|0.351|64.029 [59.379, 68.615]|48.658 [41.410, 59.160]|178|
|fixed/reference_consequence_base_effect|62.207|0.304|62.888 [57.346, 68.274]|47.909 [40.546, 58.043]|178|
|fixed/frozen_Cosmos|59.260|0.245|60.488 [56.961, 64.071]|59.176 [40.915, 68.654]|178|
|matched/ordinary_action_base|58.139|0.262|61.585 [58.445, 64.722]|46.816 [40.196, 56.146]|178|
|matched/ordinary_action_base_effect|58.506|0.329|63.146 [60.090, 66.318]|50.468 [43.464, 56.630]|178|
|matched/reference_consequence_base|80.981|0.709|82.579 [79.589, 84.964]|42.447 [33.908, 52.621]|178|
|matched/reference_consequence_base_effect|81.149|0.714|82.458 [79.703, 84.728]|39.451 [31.390, 51.820]|178|
|matched/frozen_Cosmos|47.065|0.076|54.779 [50.135, 58.629]|57.303 [43.611, 67.578]|178|

动作三个seed的联合偏好先取均值定义判对／判错组；所有生成条件使用同一分组。符号相同记1，包含0的不同符号记0。生成条件各3×3单元的统计先分别计算后等权平均。每个单元和有效组数保存在audit.json。差分结构在动作判错组准确率低于普通适配，与动作痕迹解释相容；2a缺项使本轮不能按预设标准认定C。

## 3. 动作之外的增量

|组合条件减交叉拟合校准D|选择准确率差，百分点|AUROC差|选择门槛|AUROC门槛|
|---|---|---|---|---|
|ordinary_action_base|-0.061 [-0.300, 0.175]|-0.000 [-0.001, 0.000]|False|False|
|ordinary_action_base_effect|-0.182 [-0.362, 0.000]|-0.001 [-0.002, -0.000]|False|False|
|reference_consequence_base|-0.273 [-0.488, -0.112]|-0.001 [-0.003, 0.000]|False|False|
|reference_consequence_base_effect|-0.091 [-0.256, 0.066]|-0.001 [-0.002, -0.000]|False|False|
|frozen_Cosmos|-0.061 [-0.206, 0.053]|0.000 [-0.001, 0.001]|False|False|
|real_future|-0.364 [-2.894, 2.209]|0.011 [0.001, 0.021]|False|True|

按任一生成条件任一指标区间下界大于0的规则，本轮结论为无可检出增量。真实未来D+R的AUROC增加，但配对选择没有可检出增量，该参照受同一小参数组合工具限制。动作联合偏好准确率与独立候选分数差的准确率分别处理，避免混淆。

## 4. 幅度和方向

|条件|配对类型|范数比均值/中位数|余弦均值|有效数/配对数|幅度MSE|方向MSE|总MSE|
|---|---|---|---|---|---|---|---|
|冻结Cosmos|mixed|0.486/0.453|0.053|3299/3299|0.653|1.499|2.152|
|冻结Cosmos|same_outcome|0.498/0.461|0.039|3685/3809|0.585|1.345|1.930|
|ordinary_action_base|mixed|产物缺失，未计算|0.025|3299/3299|未计算|未计算|2.267|
|ordinary_action_base|same_outcome|产物缺失，未计算|0.020|3685/3809|未计算|未计算|2.026|
|ordinary_action_base_effect|mixed|产物缺失，未计算|0.026|3299/3299|未计算|未计算|2.306|
|ordinary_action_base_effect|same_outcome|产物缺失，未计算|0.022|3685/3809|未计算|未计算|2.061|
|reference_consequence_base|mixed|产物缺失，未计算|0.067|3299/3299|未计算|未计算|2.796|
|reference_consequence_base|same_outcome|产物缺失，未计算|0.052|3685/3809|未计算|未计算|2.495|
|reference_consequence_base_effect|mixed|产物缺失，未计算|0.067|3299/3299|未计算|未计算|2.812|
|reference_consequence_base_effect|same_outcome|产物缺失，未计算|0.051|3685/3809|未计算|未计算|2.516|

幅度项为(‖Δpred‖−‖Δtrue‖)²/d，方向项为2(‖Δpred‖‖Δtrue‖−内积)/d，d=196608。原始平方范数和内积均值也保存在audit.json。真实范数不大于1e-8时不计算范数比和方向，仍保留MSE。适配器只有成对MSE与余弦缓存，缺少预测范数和内积，无法唯一分解。因此无法判断差分结构更高MSE主要源于幅度还是方向。保留余弦说明方向对齐程度，无法替代完整分解。

## 5. 收敛对照

|条件/seed|1000验证MSE|1500验证MSE|2000验证MSE|1500→2000下降|相对下降 %|best|
|---|---|---|---|---|---|---|
|ordinary_action_base/195|0.121559|0.121178|0.120474|0.000703|0.581|2000|
|ordinary_action_base/196|0.124302|0.126827|0.125322|0.001504|1.186|1000|
|ordinary_action_base/197|0.123581|0.121758|0.118969|0.002789|2.291|2000|
|ordinary_action_base_effect/195|0.122460|0.123444|0.123643|-0.000199|-0.161|1000|
|ordinary_action_base_effect/196|0.124075|0.123218|0.123488|-0.000270|-0.219|1500|
|ordinary_action_base_effect/197|0.125688|0.122855|0.120343|0.002512|2.045|2000|
|reference_consequence_base/195|0.124249|0.117475|0.113033|0.004443|3.782|2000|
|reference_consequence_base/196|0.123788|0.118655|0.114969|0.003687|3.107|2000|
|reference_consequence_base/197|0.122373|0.117766|0.114795|0.002971|2.523|2000|
|reference_consequence_base_effect/195|0.123971|0.118568|0.112975|0.005593|4.717|2000|
|reference_consequence_base_effect/196|0.124217|0.118328|0.114601|0.003726|3.149|2000|
|reference_consequence_base_effect/197|0.122518|0.117212|0.113690|0.003522|3.005|2000|

差分结构六次均继续下降，1500→2000平均相对下降3.380%；普通适配平均0.954%，其中4/6继续下降、2/6略回升。不能把普通适配全部称为平台。固定预算下两结构收敛程度不同是解释限制；后续若讨论公平性，需要按收敛程度匹配，当前没有续训或据此改变原比较。

## 复核后的A/B/C解释

A未获支持，固定读出相对冻结模型区间跨0。B不能排除，但证据不足以认定它是唯一解释。C在动作判错分组上有相容证据，缺少2a关键特征使联合判定无法完成。第3项未检出预测图像在动作之外的增量。上述结论只针对既有固定数据、读出工具和组合协议。

## 评估协议的后续讨论

这说明在现有固定数据与读出协议下，预测图像无法在动作之外证明价值。下一步需要讨论评估协议，而不是继续调整生成结构。

## 复算与完整性

test锁SHA-256为 `95da0013e3342a6523eb4a08de81a8261ffb875ffce0cefea2e44386bbc2fbe0`，计算前后均核对。未训练任何生成器、未生成新RGB、未运行Cosmos推理、未加载任何生成器或视觉评分模型。仅进行了CPU岭回归和小参数逻辑回归拟合。原始manifest和输入分数文件哈希见audit.json，源码及最终交付提交见delivery.json。

服务器仓库运行命令为 `CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 /srv/wam/user/.local/bin/uv run --no-project --python /srv/wam/code/CureWM/.venv-model/bin/python offline_audit_20261112.py`。输出位于独立offline_audit_20261112目录，旧轮次文件保持原内容。
