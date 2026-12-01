动作是否太像？按预先给定的执行命令筛查定义，整体 530/562（94.306%）和 development 129/141（91.489%）的状态四候选都接近，主判定与九格综合均为 COLLAPSED。
这解释了什么？裁剪前已有相似性，使反事实动作覆盖窄成为首选解释之一，但现有近远比较没有识别出它造成了多少异结果缺口，小命令差仍可触发明显物体、接触和最终成败差异。
下一步需要采数据吗？当前推荐零新增采集，先沿现有 development 的 7 个异结果状态追踪首次物体或接触分叉及其后的统一续策略行为。

# 四候选执行动作诊断

运行 ID `20261120T102100Z`。数据日期沿用冻结版本，运行时间采用 UTC。

## 数据身份与分母

r6 的 `directory/path_map.json` 指向 `revision_20261118/final_audit`。本次以 `candidates.json`、`states.json`、`source_dispositions_80.json` 为合并集合，按来源、state ID、candidate ID、slot 0–3 和 decision step 对齐。原 pilot 134 状态与新增 428 状态分别匹配 `collect.execution.json` 的 parent-pilot 身份和修订身份。脚本第一次只匹配修订身份时停在 pilot，随后修正为这项已有绑定，统计使用全部冻结数据。

|范围|来源|候选|完整状态|成功 / 失败|异结果状态 / 无序对 / 来源 / 任务|
|---|---:|---:|---:|---:|---:|
|整体|80|2248|562|2085 / 163|30 / 93 / 20 / 7|
|development|20|564|141|520 / 44|7 / 22 / 5 / 5|

以上整数全部精确相符。有效动作分母为 562 和 141，缺失为 0，没有无有效状态的来源或任务，将缺失全算近或全算远的结果相同。正式 test 打开数为 0。development 原门槛 40 状态、16 来源、8 任务，实际 7、5、5，仍为 fail。恢复、文件完整性、slot 和公开数据审计继承 r6 与交付，本次只核对动作字段哈希及运行代码绑定。

## 尺度与计算

实际运行的 `controlled_model.py`、`controlled_runtime.py`、`controlled_common.py`、`controlled_contracts.py` 哈希与 final audit 相符。`controlled_runtime.py` 的 proposal 队列从 `executed_actions` 开始，逐步传给 `env.step`，读取的 16×7 与 `full_executed[:16]` 精确相等。维度依次为 xyz 平移、xyz 轴角旋转、夹爪。共同前缀、续策略块和 `model_actions` 均有各自字段。

LIBERO wrapper 默认 Panda 与 OSC_POSE，控制输入七维范围均为 [-1,1]。平移输出范围为 ±0.05 m，旋转输出范围为 ±0.5 rad，均是控制目标增量尺度。夹爪 `PandaGripper.format_action` 将负号解释为开、正号为合、零为保持内部命令，并依赖内部累积状态。零点作为中性命令可以核实。命令类别与真实物体接触分别统计。

每对在相同步、维度相减并除以全量程 2，分别对 16×3 平移、16×3 旋转、16×1 夹爪求 RMS。D_s 取六对和三组中的最大值。最大单步差取对应组各维、各步、各对的最大绝对归一化差。5% 是本次工作阈值，尚无物理等效校准，不能解释为末端位移 5%。

r_s 使用同一执行端尺度和零中性点，分子为六对 16×7 Frobenius 距离均值，分母为四块 Frobenius 范数均值。近静止定义为四块中最大的全七维归一化命令 RMS≤1%，这是补充命令统计。全零且相等状态始终保留于 D_s 主分母。

## 主判定与九格

表内数值是 D_s 小于阈值的状态比例。来源与任务等权先算组内比例再求组均值。九格均为 COLLAPSED，九格范围表达敏感性，不能作为置信度。

|阈值|整体 状态等权|整体 来源等权|整体 任务等权|development 状态等权|development 来源等权|development 任务等权|
|---|---:|---:|---:|---:|---:|---:|
|4%|94.128%|94.615%|94.436%|90.780%|92.438%|91.900%|
|5%|94.306%|94.771%|94.603%|91.489%|93.063%|92.566%|
|6%|94.484%|94.867%|94.775%|91.489%|93.063%|92.566%|

整体九格范围 94.128%–94.867%，development 为 90.780%–93.063%，均未跨判定区间。

### 分布与动作维度

下表先以状态内六对最大组 RMS 汇总。单位均为控制全量程百分比。完整分位数和六对描述性池化分位数见 summary，后者共享状态，不能作为独立重复。

|范围 / 指标|Q50|Q90|Q95|Q99|最大|
|---|---:|---:|---:|---:|---:|
|整体 D_s|0.334%|1.000%|8.273%|25.000%|85.530%|
|整体 translation|0.333%|0.757%|1.117%|2.148%|4.188%|
|整体 rotation|0.092%|0.138%|0.162%|0.244%|0.480%|
|整体 gripper|0.048%|0.120%|8.273%|25.000%|85.530%|
|development D_s|0.332%|1.576%|23.143%|25.006%|85.530%|
|development translation|0.332%|0.955%|1.372%|2.407%|4.188%|
|development rotation|0.093%|0.133%|0.161%|0.232%|0.273%|
|development gripper|0.048%|0.509%|23.143%|25.006%|85.530%|

|最大单步归一化差|平移|旋转|夹爪|
|---|---:|---:|---:|
|整体|12.344%|1.100%|100.000%|
|development|12.344%|1.080%|100.000%|

整体 530 个状态四条都近，19 个满足三条两两近、其余一条与三条全远。剩余 13 个含多簇或更分散的夹爪差。六对接近数直方图为 0对 3 状态、1对 7、2对 3、3对 19、6对 530。development 对应为 1、3、1、7、129。

整体全部 32 个 D_s≥5% 状态，以及 development 的全部 12 个，都只有夹爪组越过 5%。平移最大组 RMS 为 4.188%，旋转为 0.480%。整体 g_dir 为 537/562（95.552%），g_mag 为 520/562（92.527%），development 分别为 132/141（93.617%）、127/141（90.071%）。g_mag 要求每个对应时刻四条绝对值极差严格小于 0.02。25 个整体状态存在夹爪开合类别分歧，其中 22 个仅分歧 1 步，development 为 9 个中 8 个仅 1 步。单步分歧最大可达全量程 100%，逐状态表保留了步数和最大差发生时刻。

r_s 整体中位数 0.007678、Q95 0.078758，development 中位数 0.007832。零分母、全零相等、近静止命令状态均为 0。整体分母最小 2.014、中位 2.593、最大 3.148，development 为 2.031、2.608、3.008。夹爪持续非零命令影响范数，因此主判断使用绝对全量程距离。

### 裁剪前后

raw_actions 与 executed_actions 使用同一执行端尺度。整体 23993/251776 标量被裁剪（9.530%），2247/2248 候选至少一处被裁剪。development 为 6096/63168（9.650%）、564/564。所有变化均在夹爪维，平移与旋转的裁剪数为 0。最大裁剪改变量占全量程 4.415%，development 3.396%。

裁剪前 D_s 中位数仍为 0.3339%，Q95 为 8.439%。裁剪前远、裁剪后近的状态在 4%、5%、6% 阈值下分别为 0、1、0。唯一 5% 跨界为 `state_4725f0a5ce5ba4b9dd882824809ec9b2`，由 5.658% 降为 4.884%，属于 development。由此优先定位到执行端裁剪之前的采样动作分布。raw_actions 已经完成数据尺度反归一化，该对照仍不足以单独区分网络输出与上游动作表示。

## 标签联结后的结果

|范围 / 结果组|状态|D_s Q50|D_s Q95|D_s 范围|接近状态|来源|
|---|---:|---:|---:|---|---:|---:|
|整体 all_success|501|0.323%|3.504%|0.126%–80.444%|477|79|
|整体 all_failure|31|0.734%|28.701%|0.162%–85.530%|24|4|
|整体 mixed|30|0.396%|1.891%|0.146%–20.074%|29|20|
|development all_success|125|0.324%|6.858%|0.135%–25.009%|118|20|
|development all_failure|9|9.169%|61.319%|0.299%–85.530%|4|1|
|development mixed|7|0.337%|1.334%|0.146%–1.634%|7|5|

三组分布大幅重叠。整体近状态异结果率为 29/530（5.472%），远状态为 1/32（3.125%），development 为 7/129（5.426%）和 0/12。现有数据没有呈现动作越远异结果越多的关系，这些非随机近远组也不足以估计多样性的因果效果。整体 31 个全失败状态集中于 4 来源，其中 30 个来自 3 来源，development 全部 9 个全失败都来自 `group_bca90324a093c0b0417ed99a` 的 stove 任务。异结果整体来自 20 来源，每来源最多 3 状态，development 为 5 来源。

### 任务、来源与阶段

任务短名按原任务中黑碗的位置命名。详细 ID 与来源等权结果见逐状态表和 summary。

|物体位置|整体状态|接近状态|接近比例|异结果状态|
|---|---:|---:|---:|---:|
|between_the_plate_and_the_ramekin|44|42|95.455%|8|
|from_table_center|52|50|96.154%|0|
|in_the_top_drawer_of_the_wooden_cabinet|70|67|95.714%|5|
|next_to_the_cookie_box|58|54|93.103%|0|
|next_to_the_plate|58|54|93.103%|2|
|next_to_the_ramekin|57|55|96.491%|2|
|on_the_cookie_box|43|42|97.674%|0|
|on_the_ramekin|48|46|95.833%|8|
|on_the_stove|72|63|87.500%|4|
|on_the_wooden_cabinet|60|57|95.000%|1|

32 个远状态分布于 27 来源，stove 的上述 development 来源占其中 5 个。stove 整体接近率 87.5%，其余任务为 93.1%–97.7%。decision step=0 的 80 个状态全部近，其中 12 个异结果。异结果只出现在 step 0、16、32、48、64，数量依次 12、8、7、2、1。step≥80 的记录中没有异结果，较晚状态的少量夹爪差及全失败来源影响尾部，不能将后段较低接近率解释为更高的选择价值。

### development 七个异结果状态的配对比较

每对距离仍取三组 RMS 最大值，先在每个状态内分别求异结果对和同结果对均值。22 个异结果对和 20 个同结果对共享 7 状态、5 来源，未作独立样本检验。

|state ID|step|k|异结果对均距|同结果对均距|
|---|---:|---:|---:|---:|
|state_0045d32c467256da93ce62dd33409940|64|3|0.300%|0.302%|
|state_030c8e9a5f05ca0e9b30ff8498051a89|0|3|0.126%|0.143%|
|state_0453b6347c59bb94eb3e69b60132f848|0|2|0.297%|0.293%|
|state_66975859a1227f97838d796aab84d541|48|3|0.227%|0.209%|
|state_a6e254f10349e72d7353cc206c6c3b01|32|3|0.322%|0.279%|
|state_ca0da09ea5510b186c7f3a85dfcfb569|0|3|0.997%|0.854%|
|state_f12b07a5c2e04f8eb8b903e3621b5bf9|0|3|0.474%|0.477%|

7 状态中 4 个异结果对均距更大，3 个更小。状态等权的均距差仅为全量程 0.0265 个百分点，保留描述性解释。

**固定实例** `state_ca0da09ea5510b186c7f3a85dfcfb569`，来源 `group_600d4dd1c1c49e7fb6e23426`，between-plate-and-ramekin 任务，step=0。slot 0–3 seed 为 2120796442、4200372763、3029537830、878549425，最终标签为 [1,1,0,1]。slot0 的 `candidate_bcfa7b19f9d226cc1aacfc45d33c4410` 与 slot2 的 `candidate_dec76c8edf712b955c5d495ceba6443f`，平移/旋转/夹爪 RMS 分别为 1.633864% / 0.123013% / 0.078077%，D_s=1.633864%。异结果对均距 0.997150%，同结果对 0.853754%。t+16 四条物体位姿相同、接触均为 [0,0]，但 slot0/2 双视角 MAE 为 1.3278 / 4.2239（uint8）。四条前 16 步均未成功，成功分支首次成功在相对第 75 步。它支持先追踪后续观测与统一续策略的分叉，当前帧尚不能定位物体失败。

**反例** `state_0045d32c467256da93ce62dd33409940`，来源 `group_21e3239e4441066f8f6e8f09`，top-drawer 任务，step=64。slot0 `candidate_3fef5efcb45e8fd8052d98f687a61e7f` 与 slot1 `candidate_221c1a34c9993edc57bd6dd5da6e8aa9` 的三组 RMS 为 0.285212% / 0.103145% / 0.074967%，状态 D_s 仅 0.313158%。t+16 两者物体位置相差 0.053755 m，姿态角差 0.410672 rad，接触分别 [1,1] 与 [0,0]，primary/wrist MAE 为 2.2176 / 12.3600。最终 [1,0,1,1]，成功分支在相对第 71、72、74 步首次成功，前 16 步均未成功。该状态异结果对均距 0.300327% 还略低于同结果对 0.302353%。命令接近足以与明显物理分叉共存，不能据阈值将这些候选合并为等效动作。

另一个对照是 development 的 `state_77e17c0bab74b37cb0b802f7af24572d`，next-to-plate，step=48。D_s=25.0000%，夹爪第 3 步出现近全量程开合分歧，t+16 最大物体位置差 1.131 cm，slot1/2 图像 MAE 为 2.9350 / 16.9651，但最终四条都成功，首次成功在相对 42–45 步。整体另有一个远且物体差>1cm的全成功状态，共 2 个。这与统一续策略将多条分支带回成功相符，仍不足以区分后续纠正与原差异本来对成败无关。

### t+16 与分支标签

|口径|整体成功候选 / 2248|development 成功候选 / 564|
|---|---:|---:|
|第16步当时成功|259|64|
|前16步内曾成功|292|71|
|分支结束前曾成功|2085|520|

第16步状态和最终标签不一致为 1826/2248、456/564，前16步曾成功与最终不一致为 1793/2248、449/564。development 七个异结果状态的 28 候选在前16步全部未成功。最终标签覆盖剩余分支，续策略每16步查询同一个冻结策略，并使用由来源与绝对时刻确定的共同外部 seed，观察和实际输出随分支状态变化。

整体 t+16 状态内最大物体位置差中位数 0.603 mm，Q95 4.142 mm，最大 53.755 mm，姿态角差中位数 0.002193 rad。整体 530 个近状态中，33 个 t+16 接触不同，136 个前16步接触序列不同，说明细小命令差可传到接触。development 129 个近状态对应为 6 和 32 个。仅 development 读取双视角 t+16 图像，逐对数值留表。相邻帧与分支间差异包含真实运动。缺同起点同动作重复，因此无法给重放噪声 z-score。

r6 `shortcut_audit.json` 中动作 L2 与成功关联 AUC 为 0.76049，成功/失败均值为 5.15777/4.72270，slot AUC 为 0.51849。slot 成功数为 130、128、131、131，各141候选。幅度与成败的跨候选关联仍受任务、阶段和来源影响，同状态候选距离是另一统计量。

## 最可能的解释与改判条件

我最怀疑当前原生采样在同一输入附近已经非常集中，因为平移与旋转在裁剪前后都接近，夹爪裁剪只让一个状态跨过主阈值，r_s 也普遍很小。四个 seed 在每个状态都不同，`seed_for` 包含 slot，`get_action` 将它传给生成器，生成器用该 seed 创建 NumPy RandomState 初始噪声。`Policy.actions` 每次发送新查询并使用独立编号文件，文本 embedding 缓存与动作输出分开。已有 final audit 还绑定了 24260 份实际查询。由此没有发现 seed 被忽略或动作缓存键碰撞的代码证据。

实际5步去噪、variance scaling关闭，与本地 NVlabs 官方仓库提交 `18a2accadf4e7a3531e56754102af5a24d2316da` 的评估示例一致，该仓库 tracked diff 为空。模型 `generate_samples_from_batch` 的 guidance 默认值为1.5。ready 配置残留 `task_suite_name=libero_goal`，实际环境、语言与源 BDDL 属 LIBERO-Spatial，`get_action` 没有引用该配置项，统计文件也由显式路径加载。它可作为配置整洁度线索，目前不足以解释候选相似。所有检查均为只读代码与记录核查。

因此首选解释是原生候选覆盖窄，加上多数来源和阶段在共同续策略下都能成功，使可排序的最终成败对有限。特定去噪数、variance scale 或 checkpoint 的因果作用尚未建立，无法将任一项称为根因。若后续对既有字段的追踪显示近候选在更多独立来源中稳定跨越接触分界，且最终失败在续策略前已可辨，就应下调普遍相似性作为主要覆盖瓶颈的解释，将重点转向接触敏感性。若代码或查询记录出现相同初始噪声、错配输出或缓存碰撞，则改判为工程问题。当前反例已经限定了把所有近候选视作相同后果的解释。

## 现有候选的离线选择上限

每状态随机选择成功率 k/4，事后最优为 1[k>0]，逐状态差值再按相同权重汇总。

|范围|权重|随机选择成功率|事后最优成功率|最大提升百分点|
|---|---|---:|---:|---:|
|整体|状态|92.749%|94.484%|1.734875|
|整体|来源|95.319%|96.937%|1.617493|
|整体|任务|93.515%|95.290%|1.774596|
|development|状态|92.199%|93.617%|1.418440|
|development|来源|94.970%|96.538%|1.568948|
|development|任务|94.166%|95.714%|1.548246|

整体 k=0、1、2、3、4 的状态数为 31、3、3、24、501，development 为 9、0、1、6、125。整体状态等权提升分子为 9.75 个状态成功概率单位，除以562，development 为2.0除以141。这是已记录四候选相对均匀随机的离线最大空间。实际排序尚无测得收益，相对默认策略的闭环成功率增量也尚未测得。

## 三条路线与唯一当前推荐

|选择|能改变的决策|最小工作与成本依据|停止条件|
|---|---|---|---|
|① 零新增采集，当前推荐|现有最终异结果能否支持接触敏感的短期后果问题|固定7个 development 异结果状态、5来源、28条既有候选，按物体/接触第一次分叉，对齐既有续策略查询输入和动作。新增来源/状态/候选均0，GPU小时0，只输出小型CPU表|7状态查完即结束。若分离只在续策略后出现，且前16步签名跨来源不一致，则停止将最终标签用作 t+16 失败监督|
|② 最小 LIBERO 单因素对照，条件备选|variance scaling是否能拓宽同起点执行命令|数学上的最小配对为1个已有来源、1状态，固定原4 seed，与4条已有候选对照4条新候选，只将 use_variance_scale False改为True，共8候选。它只检验该checkpoint机制，不提供总体功效。GPU小时与磁盘峰值未知，历史19.781设备小时混含恢复和完整80来源采集，无法可靠折算|四条匹配候选结束。若平移旋转仍<5%而只增夹爪尖峰，停止据此扩展。命令变宽仍需另证后果覆盖|
|③ RoboCasa 文本预审，条件备选|同状态分支协议可行性|现有证据对同状态分支、统一续策略、可靠恢复均未知。首先查 get-state/reset-to-state 的 checkpoint 契约，是否含控制器goal、夹爪内部命令、物体及随机状态。文本检查GPU小时0，无二进制下载|找不到完整可序列化checkpoint契约则停止预审。整体成功率较低不足以推断同状态异结果更多|

推荐①。它用已经存在的可比字段回答下一项决策，且当前最终成功排序的离线上限只有约1.4–1.7个百分点。②仅在未来确需区分采样尺度解释时有机制对照价值，其1来源规模属于最低可辨对照，没有总体代表性保证。③目前先缺协议证据。本次诊断至此结束，未来采样方案是条件备选。

公开 branch-rollouts 沿用 r6 已有审计。已有分支可切前16步动作和对应图像，整条轨迹的成败不能直接解释为这16步动作在统一续策略下的效果。公开数据与当前主数据保持分离。

## 复算、资源与交付

```sh
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 UV_OFFLINE=1 /srv/wam/user/.local/bin/uv run --offline --no-project --python /srv/wam/code/WAMFailureRoutes/.venv/bin/python python -B /srv/wam/data/WAMFailureRoutes/libero_spatial_action_consequence_20261116/revision_20261118/proposal_diversity_cpu/20261120T102100Z/analyze.py --out /srv/wam/data/WAMFailureRoutes/libero_spatial_action_consequence_20261116/revision_20261118/proposal_diversity_cpu/20261120T102100Z
```

`--finalize-only` 只从现有 summary 和逐状态 CSV 重建报告与哈希清单。标准入口完成两阶段分析后也会生成五件交付。逐状态表中的 JSON 单元格保留slot顺序候选路径、seed、六对RMS、最大单步差、短期标签和后果，方便复算固定实例。

CPU字段分析约 13.84 分钟，Python峰值RSS 64.9 MiB，时间不含报告渲染与同步。CUDA_VISIBLE_DEVICES为空，uv offline，未导入模型或仿真运行时。

整个P在分析前后主快照的apparent大小为 133.709 GiB，allocated为 133.977 GiB，父子目录没有相加。最终snapshot见summary，项目上限256 GiB，服务器输出与临时峰值上限2 GiB，本次没有磁盘临时数组，五件产物约4 MiB，保守峰值界64 MiB。服务器写入文件系统始终远高于30 GiB余量。累计写入I/O未专门测量，独立于项目保留量。

本地小型镜像单列为 `LOCAL_WORKSPACE/outputs/libero_spatial_action_consequence_20261116/proposal_diversity_cpu/20261120T102100Z`，同步前文件系统可用 1309.6 GiB，最终字节数由summary单列。SHA256SUMS.txt覆盖另四件产物且排除自身，同步后以该清单逐项核验。

### 关键输入引用

每项的路径、字节数、SHA-256均完整保存在summary.inputs。以下路径以服务器为准。

- `/srv/wam/data/WAMFailureRoutes/libero_spatial_action_consequence_20261116/revision_20261118/directory_first_cpu_20261120_r6/directory/path_map.json`，SHA-256 `de1e5934652cf3b7d3b52b5214698549095795881424400ee2c6986480170670`。
- `/srv/wam/data/WAMFailureRoutes/libero_spatial_action_consequence_20261116/revision_20261118/directory_first_cpu_20261120_r6/diagnosis_manifest.json`，SHA-256 `82e8abba6a5ccbd61ec4819b11166cfda664e1db2e93e25a5c1d431371ad3213`。
- `/srv/wam/data/WAMFailureRoutes/libero_spatial_action_consequence_20261116/revision_20261118/directory_first_cpu_20261120_r6/shortcut_audit.json`，SHA-256 `3bfc8b43446a14c7d7ea31842a24e4a979d94a341d90ddc9572dcba46040533c`。
- `/srv/wam/data/WAMFailureRoutes/libero_spatial_action_consequence_20261116/revision_20261118/directory_first_cpu_20261120_r6/short_term_vs_final_label_audit.json`，SHA-256 `a9b1a4e8efe8525584a5be4e12cedbffd8854207a328bf64f1eda2f38fede0ff`。
- `/srv/wam/data/WAMFailureRoutes/libero_spatial_action_consequence_20261116/revision_20261118/directory_first_cpu_20261120_r6/public_dataset_field_audit.json`，SHA-256 `91bff35c298b1a7169a1fae27490dc279b21e48a9e9b68e4f22cc67cdd475996`。
- `/srv/wam/data/WAMFailureRoutes/libero_spatial_action_consequence_20261116/revision_20261118/directory_first_cpu_20261120_r6/public_dataset_review.md`，SHA-256 `5e16093d73d8acc7bf596da93908600dafcbf2c20e399e6ab7fa506b3176cbf1`。
- `/srv/wam/data/WAMFailureRoutes/libero_spatial_action_consequence_20261116/revision_20261118/directory_first_cpu_20261120_r6/public_dataset_protocol_risks.json`，SHA-256 `9109fde0b0ec79704816dd487b6f22fcd43a28dcad74043d93501445fc3d9df7`。
- `/srv/wam/data/WAMFailureRoutes/libero_spatial_action_consequence_20261116/revision_20261118/delivery_20261119/DELIVERY.md`，SHA-256 `39b79681676c9d823d4c622962e0258cea40c84a69b5c10bfc703e6087f3b50e`。
- `/srv/wam/data/WAMFailureRoutes/libero_spatial_action_consequence_20261116/revision_20261118/collection_identity.json`，SHA-256 `6c351e21b28646990a1408d4758dc2d22f407d780c7d958148372a43fe29a277`。
- `/srv/wam/data/WAMFailureRoutes/libero_spatial_action_consequence_20261116/revision_20261118/collect.execution.json`，SHA-256 `1cd5446f7bc77709f70fa7cc2f1e62c79d47508a3984142b48385fe0633ebb2a`。
- `/srv/wam/data/WAMFailureRoutes/libero_spatial_action_consequence_20261116/revision_20261118/final_audit/candidates.json`，SHA-256 `7265e49a74a0678b5ab9dda4d93f8306f5a7991e37e0a8b2930288a31fe94b32`。
- `/srv/wam/data/WAMFailureRoutes/libero_spatial_action_consequence_20261116/revision_20261118/final_audit/states.json`，SHA-256 `75a1f4de80fbcff240a11e653384f39ddc80f348823f9d381c947002aaaabebc`。
- `/srv/wam/data/WAMFailureRoutes/libero_spatial_action_consequence_20261116/revision_20261118/final_audit/source_dispositions_80.json`，SHA-256 `a0971cabd0f5524515a157b45a189ec6d475c36e4c4a6b18f051c650be1dd684`。
- `/srv/wam/data/WAMFailureRoutes/libero_spatial_action_consequence_20261116/revision_20261118/final_audit/audit_summary.json`，SHA-256 `2515a1ae13d7e3947dadeadad58a3b36b947f407788295ebcac1aca6656aed98`。
- `/srv/wam/data/WAMFailureRoutes/libero_spatial_action_consequence_20261116/revision_20261118/final_audit/development_gate.json`，SHA-256 `b3da03506dbd6a3372e4fd6613530d18127b86e005b578ad79a3186612ad9671`。
- `/srv/wam/data/WAMFailureRoutes/libero_spatial_action_consequence_20261116/qa/model_interface.json`，SHA-256 `6fcb2170d7931c7feba7e7bfa299ba21c14c16382b5a183b21774895b2e5a56b`。
- `/srv/wam/code/WAMFailureRoutes/controlled_model.py`，SHA-256 `c137dd68baead99af8623737c5c34dcd569f535ff117ed29472fd5fa0dddc8d1`。
- `/srv/wam/code/WAMFailureRoutes/controlled_runtime.py`，SHA-256 `a375bc34692310b66ff856d8e3472a72319df822cf2bb549b9189ed9f0823772`。
- `/srv/wam/code/WAMFailureRoutes/controlled_contracts.py`，SHA-256 `8dd2bbaca3ac4570ed649f3d441177fef39d4eb7e4c2867aa1a374ba06073afe`。
- `/srv/wam/user/LIBERO-plus/.venv/lib/python3.10/site-packages/robosuite/controllers/config/osc_pose.json`，SHA-256 `07f3a8b41d3eecc8a36700a85bd8207ee3fbc36eb73f6a2248340c96770d1e45`。
- `/srv/wam/user/LIBERO-plus/.venv/lib/python3.10/site-packages/robosuite/controllers/osc.py`，SHA-256 `cfa62a0e719bc53ef0c701efa66f7b3e2272d4fca2150ec73c05bb145eba85cb`。
- `/srv/wam/user/LIBERO-plus/.venv/lib/python3.10/site-packages/robosuite/models/grippers/panda_gripper.py`，SHA-256 `a3760a8fc4599fa6f79914304b82466f3c1bda1a945943ca693bb57f00dc59eb`。
- `/srv/wam/user/LIBERO-plus/.venv/lib/python3.10/site-packages/robosuite/robots/single_arm.py`，SHA-256 `d233b1b785e8f88ffb5df1357666b02a397ae930ce98181b079e0496ab35fc57`。
- `/srv/wam/user/LIBERO-plus/liberoplus/liberoplus/envs/env_wrapper.py`，SHA-256 `87699d69f5fe9233ca5c5160dca55390494bc75c3543fc108027be9301b97f4c`。
- `/srv/wam/code/CureWM/third_party/cosmos-policy/cosmos_policy/experiments/robot/cosmos_utils.py`，SHA-256 `a95c74f33f519f4c0ce048c3ba2694989d3a7c431bf0f324a274413cde4c0b47`。
- `/srv/wam/code/CureWM/third_party/cosmos-policy/cosmos_policy/experiments/robot/libero/run_libero_eval.py`，SHA-256 `4a103710d9057e484b415da46d5b40c054abeb736e751ac80ad5a879c5b4ac10`。
- `/srv/wam/code/CureWM/third_party/cosmos-policy/cosmos_policy/models/policy_text2world_model.py`，SHA-256 `d2d6af812e2241fa0d3d8c68620447bd0f23d236412ada9bad5c849df5b848f5`。
- `/srv/wam/code/CureWM/third_party/cosmos-policy/cosmos_policy/_src/imaginaire/utils/misc.py`，SHA-256 `8307b96856e70e67d29f96b1c80bb23a6dec0b5faf5e45f5062e5d282ae3356e`。
- `/srv/wam/code/CureWM/scripts/model_runtime.py`，SHA-256 `64d91c7333d2dfd6ac30e4705fd67cdc7ea66173eb88d13e971c62af70af8b82`。
