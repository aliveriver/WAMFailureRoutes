# Goal：在服务器运行 Paired Action Hypotheses v1

你负责把本地已审核实验包部署到指定服务器，并按固定阶段完成本轮实验。用户通过启动此 Goal，授权在下述硬规则内使用 GPU，最多累计 20 GPU 小时。**不得修改、补写或重构任何代码、协议、阈值、统计、数据或 GPU 守门。**

## 本地已审核版本

- 仓库：`LOCAL_WORKSPACE`
- 实验包：`experiments/paired_action_hypotheses_v1/`
- 协议版本：3，状态 `audited_candidate_waiting_human_approval`
- `protocol.json` SHA-256：`a7fdb88d09427b83119bfbcba9ac59fe080edc1c1e7c4b558dc93eaae2d62a58`
- 实验包代码 SHA-256：`cd5d14c9874f2c6bd00817c82b91b579fc9b29334f2bfff700a132da86327327`
- 本地验证：30 项 CPU 测试通过，含共卡边界及合成端到端验证；未进行真实 GPU 验证。

如果用户后来要求更改代码，当前哈希随即失效；停止并要求重新审核，不得自行刷新哈希继续。

**共卡版本要求：** 部署上列精确版本，在启动前验证双端哈希；直接调用受监督的 `server.py`，不要沿用旧的“等空卡”外层脚本。已存在的旧 run 和失败记录原样保留；使用未占用的新 run 名称贯穿全部阶段，不复用旧代码封存的输入，不清零历史账本。旧版仍在执行时不得覆盖其代码。提示词中的 20 小时为授权上限；本次不修改协议或程序现有的累计 **8 小时**硬上限，两者取严。

## 唯一允许的服务器与路径

- SSH：`server.example.invalid`
- 仓库：`/srv/wam/code/WAMFailureRoutes`
- 数据目录：`/srv/wam/data/WAMFailureRoutes`
- 唯一新运行目录：`/srv/wam/data/WAMFailureRoutes/paired_action_study_runs/paired_20261128_reviewed_v1`
- Python 入口：服务器仓库的已审核 Linux SIM Python 环境，调用形式为 `python -B -m experiments.paired_action_hypotheses_v1.server ...`。

不得覆盖或清理已有文件。运行目录若已存在，换用新的 `paired_*` 名称并先确认本实验全局预算账本中没有未结尝试；不得递归删除任何路径。此版本仅是旧 Spatial 非 test 来源的新续跑开发研究，不是外部独立确认。

## 阶段 A：只读部署核验

1. 先检查工作区与服务器仓库状态；保留所有用户文件和未跟踪文件。记录 GPU 型号、UUID 和整卡可用显存；进程信息仅作可选诊断，读不到也不阻塞。此阶段不占用或启动 GPU。
2. 只复制/部署 `experiments/paired_action_hypotheses_v1/` 的完整审核内容，不改服务器既有源码。核对文件清单、协议 SHA-256 和代码 SHA-256。代码散列算法是包的 `package_code_sha256()`：按相对路径排序、纳入该包递归下所有 `.py` 文件和文件字节；不可使用普通文件夹 hash 冒充。
3. 服务器协议和代码 hash 必须分别与上方精确相同。任何不一致、缺文件、额外人工修改、依赖哈希不符或运行器导入错误都立即停止；不修补、不执行 GPU 阶段。

## 阶段 B：CPU 准备和回放

只在精确新目录上运行以下两个 CPU 阶段，按序执行：

1. `server.py prepare --run /srv/wam/data/WAMFailureRoutes/paired_action_study_runs/paired_20261128_reviewed_v1 --gpu-hours 8`
2. `server.py cpu-replay --run /srv/wam/data/WAMFailureRoutes/paired_action_study_runs/paired_20261128_reviewed_v1`

先只读核实运行器确实从正确的历史计划/数据中选出 70 个白名单状态、排除原 formal test、按 source_group 形成固定拆分；确认新运行目录和输出边界均在指定 Data3 根目录内。准备阶段产生的来源数、状态数、训练/留出来源数、输入与输出哈希、预处理文件清单以及依赖文件哈希需保留并汇报。禁止把本地 Windows 合成 dry-run 目录作为服务器实验输入。

如 `prepare` 或 `cpu-replay` 失败，保留错误记录，不在相同运行目录重跑，不修改源码绕过。不得因为 CPU 回放通过就自动接着运行 Cosmos。

## 阶段 C：GPU 与正式采集

CPU 准备/回放成功且所有哈希、split 和依赖检查通过后，在同一新 run 下严格执行 `GOAL_ENTRY.md` 的 GPU 阶段顺序：`forecast-smoke`、`forecast`、`freeze`、`rollout-smoke`、`rollout`、`score`。不需要再等待用户确认；Goal 本身已授权下列预算与守门。

## GPU 硬规则

- 总 GPU 上限 20 小时，包含 Cosmos forecast smoke/full、仿真 rollout smoke/full 和所有失败尝试；服务器按所有 `paired_*` 运行目录累计。代码禁止失败后在同一个 run 重试。任何旧尝试缺少完整 `closed.json` 时，不得开始新工作。
- 严格阶段顺序：`forecast-smoke`、`forecast`、`freeze`、`rollout-smoke`、`rollout`、`score`。任一步失败就停；失败/未完成的 attempt 不得在同一 run 中重试或人工修复。
- **GPU 选卡只看启动时的空闲显存：`memory.free >= 10240 MiB` 即可共卡。** 恰好 10 GiB 放行，不加预计峰值、不另留余量，不按型号、温度、利用率或他人进程筛卡。多张卡达标时选空闲显存最多的一张；映射后、工作进程启动前复核同一门槛。
- 运行中不要求持续空出 10 GiB，其他进程加入或退出也不触发停机。实际发生 OOM 时记录失败，只停止本任务。设备身份、实验预算与数据完整性仍单独核验，不操作他人的进程。
- smoke 也消耗预算；不许跳过 smoke，不许降低重复数、候选数、来源数、检查门槛或改统计来省预算。所有结果必须是完整固定网格，不能静默丢弃失败单元。

如环境、哈希、GPU 余量、预算或阶段失败，停止本实验自己的受监督进程、保留 attempt 证据并汇报；不得另建 run 来规避全局预算，不得擅自改配置/代码重试。

## 结果解释限制

四项假设各自报告，不互相设置通过门槛。Cosmos 预测失败不能抹掉已经独立完成的其他结果，但当前固定服务阶段如果不能完整产生数据就应停止并如实报告。`E_drop` 严格复现冻结的 `max(z)-min(z)` 2 cm 区间跨度规则；此量不保证单调向下，只能称作冻结操作标签，不能擅自解释成真实方向性滑落。8 个留出 source_group 和 14 个状态规模有限，旧数据来源也已被看过，因此结论只作开发证据，不得声称外部泛化或独立确认。
