# 估计量、字段语义与事件阈值（冻结稿）

本文件是第 1 段及以后所有分析的唯一口径。写成后计算 SHA-256 并记入 `stage0/estimands.sha256`；此后不得修改。任何与本文冲突的实现都算错误，必须先停下修代码，不能改本文。

写作时点：2026-11-23。第 0 段尚未看任何 r≥1 续跑结果，也没有把事件与成败放在一起看过（阈值盲设只用了 fit 分区的物理字段，见 §4）。

---

## 1. 字段语义（在 HDF5 上逐条复核）

复核脚本：`stage0/events/semantics_probe.py`、`stage0/events/finger_geoms.py`（只读；在服务器上用 `/srv/wam/user/LIBERO-plus/.venv/bin/python` 运行）。样本：`group_f2fc6e5de7a348c564d1d05b` 的 `state_1a85e5dabf1011a3a03c78267b1aefe0/candidate_3a515b2fb386fd4f20c60f77b9f7929a.hdf5`（fit，decision_step=16）。

### 1.1 `truth/finger_contacts`

- shape `(T+1, 2)`，dtype `bool`（实测 `(205, 2) bool`，T=204 步）。
- 两列是左指、右指。`physical_mapping()`（`controlled_runtime.py:206-221`）用 `gripper.important_geoms["left_finger"] / ["right_finger"]` 取 geom 名，再对目标 body 子树的 geom 集合求交。
- `PandaGripperBase._important_geoms`（`robosuite/models/grippers/panda_gripper.py:28-35`）写的是后缀名 `finger1_collision / finger1_pad_collision`（左）与 `finger2_collision / finger2_pad_collision`（右）；场景里解析后的实际名字带 `gripper0_` 前缀（`finger_geoms.py` 实测）：
  - 左指：geom 74 `gripper0_finger1_collision`（body `gripper0_leftfinger`），geom 75 `gripper0_finger1_pad_collision`（body `gripper0_finger_joint1_tip`）；
  - 右指：geom 77 `gripper0_finger2_collision`（body `gripper0_rightfinger`），geom 78 `gripper0_finger2_pad_collision`（body `gripper0_finger_joint2_tip`）。
- 只记录"该指是否与目标物体 body 及其子 body 的任一 geom 接触"，**不记录**与桌面、盘子、其它物体的接触（`capture()`，`controlled_runtime.py:192-203`）。

### 1.2 `truth/object_pose`

- shape `(T+1, 7)` = `[body_xpos(3), body_xquat(4)]`，世界系、米；是 **body 原点**，不是质心（`capture()` 用 `sim.data.body_xpos[body_id]`）。
- 目标 body 由 BDDL `obj_of_interest` 第一个名字加 `_main`（`controlled_common.py:429-436`）。本例为 `akita_black_bowl_1_main`，其子树只有它自己，包含 41 个 geom `akita_black_bowl_1_g0 … g40`。
- body 原点与几何包络中心的 z 偏差：静止帧（prefix `sim_states[0]`）上 body 原点 z = 0.898404；用 geom 世界坐标 ± `geom_rbound` 得到的 AABB 为 [0.84279, 1.01091]，中心 0.92685，原点比中心低 **2.84 cm**。这个数被 `g0` 的 rbound=0.084 m（球包络，远大于碗的实际半径）放大，是偏差的**上界**。
- **对本项目的影响：可忽略。** `E_lift` 的基准是"同一物体同一 body 原点在 episode 初始静止帧的 z"，阈值是同一坐标的**位移**，常数偏移在相减时抵消；只要物体不整体翻转，2.8 cm 的原点—质心差不会吞掉 3 cm 阈值。物体倾斜会改变原点 z，这是 `E_lift` 的已知噪声源，写进限制，不修改定义。

### 1.3 夹爪指令通道 `full_executed[:,6]`

- 符号约定：**+1 = 闭合，−1 = 张开**。来源：`PandaGripper.format_action` 的 docstring（`panda_gripper.py`："-1 => open, 1 => closed"）。
- 数据复核（同一轨迹）：step 1 指令 −0.998 时 `proprio[:,0:2] = +0.0395 / −0.0394`（两指张开）；step 37 指令翻到 +0.994，step 39 两指变为 +0.0341 / −0.0339，step 61 变为 +0.0048 / −0.0075（闭合）。全轨迹 `gripper_qpos` 范围 [0.00315, 0.03997]，与"闭合时 qpos 趋 0"一致。
- `E_drop` 因此用 `command > +0.5` 判"指令仍闭合"。

### 1.4 终止与步数

- 所有候选 `termination = "horizon"`，`done` 全 False；`steps = 220 − decision_step`。实测 decision_step=16 的轨迹 `steps=204`、`full_executed (204,7)`、`finger_contacts (205,2)`；decision_step=0 的轨迹 `steps=220`。
- 成功不截断：`controlled_runtime.py:377-379` 只在 `env.env.done` 时 break，success 只记录不 break。复核通过。

### 1.5 三段物理对照（只看物理字段，不看成功标签）

同一条 fit 轨迹（decision_step=16，204 步）：

| step | 指令 | qpos0 | qpos1 | contactL | contactR | Δz vs 初始 (m) |
|---|---|---|---|---|---|---|
| 1 | −0.998 | +0.0395 | −0.0394 | 0 | 0 | 0.0000 |
| 21 | −1.000 | +0.0398 | −0.0397 | 0 | 0 | 0.0000 |
| 35 | −1.000 | +0.0399 | −0.0398 | 0 | 0 | 0.0000 |
| 37 | +0.994 | +0.0396 | −0.0394 | 0 | 0 | 0.0000 |
| 39 | +0.999 | +0.0341 | −0.0339 | 0 | 0 | 0.0000 |
| 41 | +1.000 | +0.0281 | −0.0252 | 0 | 0 | +0.0020 |
| 61 | +0.999 | +0.0048 | −0.0075 | 1 | 1 | +0.1079 |
| 81 | +1.000 | +0.0050 | −0.0049 | 1 | 1 | +0.0489 |
| 84 | +0.991 | +0.0031 | −0.0030 | 1 | 1 | +0.0127 |
| 86 | −1.000 | +0.0059 | −0.0049 | 1 | 1 | +0.0122 |
| 88 | −0.999 | +0.0101 | −0.0082 | 0 | 0 | +0.0148 |
| 101 | −0.997 | +0.0390 | −0.0375 | 0 | 1 | +0.0142 |

读法：先张开接近（1–36），step 37 闭合，step 61 两指都接触且物体已抬起 10.8 cm，step 86 重新张开后接触消失。与 §2.1 的描述一致。

---

## 2. 预注册事件（冻结）

所有事件在**整条轨迹**上计算，窗口从分支起点到 episode 上限，不用 `check_success` 截断。相对步 = 执行的 action 数；第一个执行动作之后的状态为第 1 步（帧索引 1）。`onset_step` 是首个满足条件的帧索引（0 表示分支起点已满足）；未发生记空。`in_block = 1[onset_step ≤ 16]`。

| 编号 | 事件 | 定义（冻结） | 类型 | 方向 |
|---|---|---|---|---|
| L1 | `E_contact` | `finger_contacts` 两列同时为真，连续 ≥ **3** 帧 | 二值 | 越大越好 |
| L2 | `E_lift` | 目标 body 原点 z 高于该物体 **episode 初始静止高度** ≥ **3.0 cm**，连续 ≥ **3** 帧 | 二值 | 越大越好 |
| L3 | `E_hold` | 两列同时为真的最长连续帧数；从未接触记 0 | 连续 | 越大越好 |
| L4 | `E_drop` | 在 `E_lift` 成立（z 已高于阈值）期间，**夹爪指令仍闭合**（`cmd > 0.5`）时两指接触同时中断 ≥ **5** 帧，且该中断内 z 的最大跌幅 ≥ **2.0 cm** | 二值 | 越小越好（打分用 1−E_drop） |
| — | `T_success` | 首次 `check_success` 的相对步；未成功按 H=220−decision_step 截尾 | 连续 | 只描述 |

补充规则：

- `z_initial` 取同一来源 `decision_step=0` 状态轨迹的第 0 帧 `object_pose[2]`（每个来源一个值；脚本 `build_initial_heights.py`，80 个来源实测范围 0.8984–1.1264 m）。
- `E_hold` 的 `onset_step` 取最长接触段的起点。
- `E_drop` 的 `onset_step` 取最早满足条件的那个中断段的起点。
- 起点标记：`start_contact = 1[both contacts true at frame 0]`，`start_lifted = 1[z[0] ≥ z_initial + 3 cm]`，`remaining_horizon = 220 − decision_step`。

### 2.1 阈值盲设的证据与理由

证据文件：`stage0/events/threshold_scan.json`（服务器同路径），只用 fit 分区 1108 个候选、277 个状态的物理字段，未读任何成功标签。

- **contact_steps = 3**：fit 上"最长接触段 ≥ t"的比例为 t=1: 96.39%、2: 96.39%、3: 96.21%、4: 95.76%、5: 94.95%、6: 94.04%、7: 92.51%、8: 92.33%、9: 91.70%、10: 90.88%。t=1→3 只掉 0.18 个百分点，是平台；t=1 会把单帧擦碰算成接触；t≥5 开始明显侵蚀（每步约 0.5–1 点）。取 3。
- **lift_cm = 3.0**：跨 1–6 cm 的事件率为 89.35%、87.82%、86.28%、84.57%、83.84%、82.76%，平滑无悬崖；最长抬起段中位数从 36 帧（1 cm）降到 22 帧（6 cm）。3 cm 在 1 cm 噪声带之上，又没到 5–6 cm 那样把短抬起全部排除。取 3。
- **drop_gap_steps = 5, drop_cm = 2.0**：fit 上只有 8.66% 的候选出现过"抬起期间闭合指令下接触中断"；最长中断的 p100=34 帧，但 p90=0；中断内最大跌幅 p100=4.24 cm、p90=0。候选规则的事件率：(gap≥3,drop≥1cm)=0.99%、(≥3,≥2)=0.90%、(≥5,≥1)=0.72%、(≥5,≥2)=**0.63%**、(≥8,≥2)=0.54%。没有任何阈值能把 fit 基率推到 2% 而不放弃"闭合指令 + 抬起期间"的核心约束，所以保留预注册的 (5, 2)，让 §5.7 的基率门控 (b) 去决定 L4 是否进入检验。
- 三个阈值都落在分布的平台/平滑段，没有为了凑基率而挑点。

### 2.2 与 §2.1 的差异

无。字段名、shape、语义、`+1=闭合`、`termination=horizon`、`steps=220−decision_step` 全部复核通过；上一轮审计把 `robot0_eef_pos`（实为 `grip_site`）当指尖的错误没有重演：本项目只用 `finger_contacts` 与 `object_pose`，两者都在 HDF5 里直接记录。

---

## 3. 抽样与加权（第 1 段）

- 分层只用 r=0 标签：M（0<k<4，N=30）、F（k=0，N=31）、S（k=4，N=501）。
- 层内顺序：`SHA256("stage1-sample", state_id)` 升序；S 层先按任务轮转（每轮每个任务取哈希最小的未选状态），再按哈希。取前 n_h 个。
- 默认 n_M=30、n_F=8、n_S=32；K=8（r=1..8）。
- 加权总体 = Σ_h (N_h/562) × 层内状态等权均值；M 层单独估计时权重 1/n_M。
- r=0 只用于分层与定权；所有估计量只用 r≥1。
- development 状态参与第 1 段的全部估计与门控，并单独报告。

---

## 4. 估计量

记号：状态 s，候选 c=1..K_c（原生 K_c=4），列 j=1..K，Y_cj ∈ {0,1}（成败或二值事件；连续事件 L3 用原值）。Ȳ_c = (1/K)Σ_j Y_cj。

### 4.1 选择空间（Y = 成功）

- O¹_s = (1/K) Σ_j [max_c Y_cj − mean_c Y_cj]
- O^in_s = max_c Ȳ_c − mean_c Ȳ_c
- O^L_s = (1/K) Σ_j [Y_{ĉ(−j),j} − mean_c Y_cj]，ĉ(−j) = argmax_c mean_{j'≠j} Y_cj'，平局取期望（对并列候选的 Y 取平均）
- R^L = (加权 Σ_s O^L_s)/(加权 Σ_s O¹_s)，不取逐状态比值的均值
- 预算曲线：a ∈ {1, 2, K/2, K−1}，枚举全部 C(K,a) 个选择列集合，在其余 K−a 列上评价，取平均。

### 4.2 重抽比例（主终点）

对每个状态：Z_cj = Y_cj − mean_c Y_cj；SS_c = K Σ_c Z̄_c²；SS_r = Σ_cj Z_cj² − SS_c；MS_c = SS_c/(K_c−1)；MS_r = SS_r/((K_c−1)(K−1))。

跨状态合并（权重 w_s）：σ̂²_c = Σ_s w_s (MS_c,s − MS_r,s)/K；σ̂²_r = Σ_s w_s MS_r,s。**合并后**再各自截断到 ≥0。

- ρ = σ̂²_r/(σ̂²_c+σ̂²_r)。σ̂²_c 截断为 0 时 ρ=1；两者都为 0 记"无变异"（不进比值，单独计数）。
- ICC(1,K) = σ̂²_c/(σ̂²_c+σ̂²_r/K)。
- 状态内版本：逐状态截断后取 ρ_s = σ²_r,s/(σ²_c,s+σ²_r,s)，仅对分母>0 的状态；Δρ_w = Σ_s T_s (ρ_success,s − ρ_L,s)/Σ_s T_s，T_s = max(0,(MS_c,s−MS_r,s)/K)+MS_r,s，用**成功**标签的分量，两边共用；只在两者都有定义的状态上算，报告纳入状态数。

### 4.3 按 r=0 类别分解（M 层）

- q̂ = 1 − (r=0 成功类在 r≥1 的平均成功率)；p̂_b = r=0 失败类在 r≥1 的平均成功率。
- ê_g、ê_b：r=0 成功类 / 失败类在 r≥1 的 L1、L2 事件率；d̂_g、d̂_b：L4 的事件率。
- "事件未发生但成功"的候选-列数（检验 L1/L2 的必要条件性）。

### 4.4 状态内排序相关（次要终点）

对每个状态、每个打分列 j：用第 j 列的分数给 K_c 个候选打分（成功，或按 §2 方向的事件分数），与该候选在其余 K−1 列上的**成功率均值**算 Spearman（平局平均秩）与 Kendall τ-b；遍历 j 取平均得 ρ_rank。打分或评价在某列全相等时该列不计；状态没有可算列时不计，报告纳入状态数。M 层按状态配对比较 ρ_rank(事件)−ρ_rank(成功)，Holm 校正（族 L1–L4）。

### 4.5 其它

- 块内预测效度：用 §2 的块内版本（各列相同，取 r=0）给候选打分，与 K 列成功率均值算 ρ_rank；M 层报告，纳入状态数 <10 时写"不可评估"。
- Δ_sel：a=1 时，按 1 列成功选 vs 按 1 列事件分数选，均在其余 K−1 列评价；必须同时给"oracle(a=1) − gain(成功,a=1)"的可用空间。
- 分半信度：K 列分两半，枚举 C(K,K/2)/2 种分法，逐状态算两半候选均值的 Spearman，两半都不全相等才纳入；Spearman-Brown 校正 r_SB = 2r/(1+r)。
- 平局：所有 argmax 在并列候选间取期望（平均），不用 slot 顺序。

### 4.6 统计

- 95% 区间：分层聚类 bootstrap，层内按 `source_group` 有放回重抽、保持各层来源数，2000 次，种子 195，百分位区间。
- 两个量比较时在同一组 bootstrap 重抽上算差值，取差值百分位区间。
- σ̂²_c 截断为 0 的重抽记 ρ=1。
- Holm 单侧 p = bootstrap 差值 ≤ 0 的比例（0 记 1/2001）；族内排序第 i 个（族大小 m）用 α_i = 0.05/(m−i+1)，区间取差值分布的 [α_i/2, 1−α_i/2] 分位；下界>0 等价于 Holm 后单侧 p<0.025。

### 4.7 配对与剔除（强制）

- L1 剔除 `start_contact=1` 的状态；L2 剔除 `start_lifted=1` 的状态；L3、L4 不剔除。
- 剔除后，ρ_success 必须在**同一剩余子集**上重算；G2 只比较配对值。
- 剔除比例单独报告；M 层剩余 <10 标"不可估"，不进 Holm 族。
- 报告 L3 时附 `E_contact` 从未发生的候选数与比例；超过一半标"E_hold 主要由 0 构成"。

### 4.8 分桶

- M 层按 decision_step：{0}、{16}、{32,48,64}。
- F、S、加权总体：0–48、64–112、128–192。
- 每桶每标签报告：状态数、剔除数、事件基率、有效状态数（MS_c,s−MS_r,s>0）、ρ 与区间；L4 另报 P(E_lift ∧ E_drop)。
- "是否由某一桶主导"：去掉任一桶后 Δρ 符号改变或变化 >0.10 → 标"对决策时刻敏感"，门控仍用合并估计。

---

## 5. 与原文的差异（逐条）

| 项 | 原文 | 本文 | 理由 |
|---|---|---|---|
| 抽样 | 两阶段：混合点必进 + 其余 1/4，逆概率加权 | 分层平衡：M 全取、F/S 取前缀、每候选 K 列 | 逐状态方差分量需要每状态 K 列；小样本下两阶段加权方差过大。O¹/O^in/O^L/R^L 定义不变 |
| 平均 | 决策点加权（两阶段权重） | M 层状态等权为主；另报加权总体 | 门控只在 M 层；总体估计用固定层权重 |
| 98% 的分解 | τ² 与交互项的比值 | MS_c/MS_r 分解后的 ρ | 同构；本文对成败与 L1–L4 分别算 |
| 事件 | 无 | L1–L4 | 本项目的新增测量 |
| 偏移幅度 | κ=0.1/0.25/0.5（2/5/10 cm） | 第 2 段取 5 cm | 原文 LIBERO 无分幅度份额；RoboCasa 上 5 cm 的 held-out 增益大于 10 cm，2 cm 最弱 |
| 闭环偏离率 | 60th 百分位，实测 35% | 默认 20%（第 4 段协议冻结前可改并记录） | 本项目 100 回合/条件，偏离率越高方差越大 |

---

## 6. 冻结

- 本文件写完后计算 SHA-256，写入 `stage0/estimands.sha256`。
- 第 0 段结束后，事件定义、阈值、估计量、剔除规则、bootstrap 与 Holm 规则一律不得修改。
- 第 1b 段只能改 K 与样本量；第 2 段只能改幅度（已在此定为 5 cm）与资源阶梯。
