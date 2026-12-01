# Paired Action Hypotheses v1

该包包含本地 CPU 检查器、服务器端分阶段运行器，以及独立的来源级评价。默认 CLI 是 CPU-only；只有显式调用 Linux `server.py` 的 GPU 阶段才可能启动 Cosmos 或仿真。当前绑定的是旧 Spatial 非 test 来源的新续跑，不是独立新来源确认。

## 四项独立结果

1. `event_prediction` 报事件概率/数值校准、Brier、log loss、AUROC/MAE、分箱校准、A/B 方向与无明显差异识别。`E_hold` 保持帧数连续，不二值化。
2. `selection` 报事件选择、直接成功预测、可靠性选择、随机、原生和事后 oracle 的成功收益。事件差异本身不被解释为收益。
3. `reliability_prediction` 报独立评价重复上的成功方差预测误差。
4. `active_generation` 只有在显式提供相同来源/状态/重复的各方法结果时才评价；否则标记 `not_tested`。Oracle 只作事后上界。

## 数据和事件

详见 [SCHEMA.md](SCHEMA.md)。事件定义来自冻结的 `outputs/headroom_event_chain_20261123/stage0/estimands.md`：L1/L2 为连续至少三帧的二值接触/抬起；L3 为最长双指同时接触连续帧数；L4 为抬起期间闭合指令下接触中断和下跌的二值滑落事件。L1/L2 初始已满足状态按冻结口径剔除；L4 基率门槛使用 `E_lift ∧ E_drop` 联合率。有效状态以精确整数 ANOVA 符号判断；零分子严格为零。Holm 只纳入预注册资格满足的事件。

输入需要来源、状态、task、固定 slot、动作、模型可见输入、起点条件、repeat 和执行后标签。模型输入 JSON 禁止未来/成功/事件真值字段；预测和候选 API 只收执行前记录。真实 outcome 需单独加载并提供采集端 UTC Unix epoch 纳秒 `observed_at_ns`，与 ledger 使用同一系统时钟基准。原始输入、协议、代码和每条预测/候选均保存哈希/provenance。

## 本地命令

以下用仓库 Python 环境，写入新目录；`synthetic-demo` 只造数据，`synthetic-run` 会跑假模型的全链路 CPU 流程。

```powershell
.\.venv\Scripts\python.exe -B -m experiments.paired_action_hypotheses_v1 synthetic-demo --output .\local_demo
.\.venv\Scripts\python.exe -B -m experiments.paired_action_hypotheses_v1 synthetic-run --output .\local_full_dryrun
```

检查预执行数据时，开发拆分不能标成确认集：

所有正式入口都要求显式传入 `--protocol`；读取预执行文件运行 `check-input` 时增加 `--pre-only`。冻结协议固定 repeat 0/1 用于选择、repeat 2/3 用于独立评价。

```powershell
.\.venv\Scripts\python.exe -B -m experiments.paired_action_hypotheses_v1 check-input --input .\preexecution.jsonl --pre-only --output .\audit.json --protocol .\experiments\paired_action_hypotheses_v1\protocol.json --candidate-count 3 --repeats 0,1,2,3
.\.venv\Scripts\python.exe -B -m experiments.paired_action_hypotheses_v1 make-split --input .\preexecution.jsonl --output .\split.json --protocol .\experiments\paired_action_hypotheses_v1\protocol.json --seed 195
.\.venv\Scripts\python.exe -B -m experiments.paired_action_hypotheses_v1 verify-split --input .\preexecution.jsonl --split .\split.json --protocol .\experiments\paired_action_hypotheses_v1\protocol.json
.\.venv\Scripts\python.exe -B -m experiments.paired_action_hypotheses_v1 analyze --input .\outcomes.jsonl --preexecution .\preexecution.jsonl --predictions .\predictions.jsonl --protocol .\experiments\paired_action_hypotheses_v1\protocol.json --split .\split.json --output .\analysis.json --selection-repeats 0,1 --evaluation-repeats 2,3
```

本地 CPU 命令只检查/分析数据，不启动真实模型或仿真。服务器运行器入口和硬件依赖固定在 `server.py`、`server_deps.py`、`historical.py`、`imagined.py`、`trials.py`；不能把单纯的 `predict` CLI 当成真实 Cosmos 调用。

命令不覆盖既有文件并拒绝 `stage1/`、`stage2/` 路径。repeat 0/1 用于模型选择，2/3 用于独立续跑评价。独立确认集不在当前版本范围内；旧 Spatial 来源的新续跑只标作开发结果。Synthetic 只验证软件路径，不声称是真实实验。

## 需审核的协议选择

- 候选 slot 0/1 定义为 A/B；slot 2 用于三候选的其余评价。选择分数并列时按并列候选均匀抽取的期望收益计分，不按 slot 顺序破平局。
- 主动生成对照暂定 `native` 为固定 seed 在 A/B 原生候选 slot 0/1 中均匀抽取一个，`unchanged` 为 slot 0 原动作；该定义需审核。
- `native` 主动生成对照是冻结 A/B 的 seed-195 等概率抽取；`unchanged` 是 slot 0 动作。两者含义刻意不同。
- 事件定向修复目前是末四步上的固定启发式，不是已验证控制器。必须先通过 server smoke、检查实测末端运动，再解释收益。
- 盲目 ±5 cm 用冻结的历史实测单位换算构造，score 会独立测实际末端位移；若整体中位不在 3.5–6.5 cm，只将该臂标记为未校准，不阻止 H1–H3 结果落盘。
- 预测差异阈值 0.10（概率）与 3 帧（保持量）、候选数 3、重复列分配和来源门槛 20 应由用户审核并在正式执行前冻结。
- 新模型特征用起点双相机、本体状态和动作；Cosmos 未来图像仅作为预测特征，不作为真值。测试数据按来源组隔离，但仍来自已经研究过的旧来源，不能称作外部确认。
- 单次新续跑的 `observed_at_ns` 来自服务器墙钟。ledger 的冻结时间也来自同一机器时钟；若 NTP/时钟状态不可信，应停止，不要把时间戳当密码学防篡改证明。

## Goal 入口

未来 Goal 规则见 [GOAL_ENTRY.md](GOAL_ENTRY.md)。运行前须审核并固定 `protocol.json` 与 package code SHA-256。Goal 不得临时改代码、事件定义、阈值、重复分配、方法或统计；任一哈希或资源守门失败即停。当前协议仅许可旧来源新续跑，不输出独立确认结论。
