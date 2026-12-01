# Stage 2 v2：冻结时间、运行授权与资源审计

日期：2026-11-27。只读检查本地及 Data3 的 `headroom_event_chain_20261123` 项目清单、草案模型的两条服务器记录，以及用户指定会话《执行 Stage 2 偏移并验证 Stage 1》（`01a216a6-68ce-7173-b97b-be44bb951d7b`）的原始任务预览。未访问其他会话、私聊、凭据、正式 test 或原始 HDF5；未运行 GPU、仿真或采集。以下 `stage2/` 均相对该项目的实验链根目录。

## 结论摘要

1. **正式偏移数据在冻结后产生，但不是所有模型启动都在冻结后。** 11-26 **15:40:36** 草案已启动模型，**15:41:08** 收到 GPU 模型就绪回复；**15:41:11** 草案汇总为 0 行。它早于正式 A 的 Stage 1 验证（16:23:30）、K=4 回归（17:22:44）和协议冻结（18:02:34）。这是相对于 v2「A 完成才进入 GPU」的执行顺序偏差；120 秒补记并不消除偏差。未见草案产出偏移查询或轨迹，也没有证据表明它提供了用于选择协议的结果。正式 B/C/D/E 均在冻结后。
2. **E 的书面决策早于首个有数据的尝试，但晚于一次 0 单元启动。** 11-27 D 的 GPU 在 03:19:42 结束，M 层门控在 03:22:54 已可用。03:43:48 的 E 初试在设备映射前因 `'CUDA_DEVICE_ORDER'` 缺失而终止；03:56:08 写入 `E_decision.json`，04:27:39 才启动首个产出单元的 `E_retry`。未发现以 E 结果补写授权的证据，亦不能写成“所有 E 启动都晚于决策文件”。
3. **预算内，共享有条件授权。** 12 条主要尝试 + 3 条历史 B/C 失败尝试计 66,726.8123 秒，再加草案保守预提 120 秒，共 **18.568559 / 25 GPU 小时**。两次共享共 73 单元、1,545.975 秒；使用共享不是违规，授权也不是任何 GPU 启动的无条件许可。
4. **清单内的本地与 Data3 交付一致。** 重新读取两端清单所列 162 个文件；162/162 两端实算 SHA-256 均等于标称值，逐件字节数相等，每端合计 19,025,117 字节（不含清单自身）。清单自身两端同为 16,505 字节，SHA-256 `7fa1aff4d72a4e2c2d813084377ce21d7beecb4b363d7136f4dd915abb5b929b`；服务器 `sha256sum -c --quiet` 退出码 0。见同目录的[双端逐项校验记录](cross_stage2_hashes.json)，这不表示整棵目录、所有原始轨迹或所有历史版本均经本次重验。
5. **没有发现根据偏移结果回改冻结输入、候选或门槛的证据。** 正式协议 SHA-256 为 `cdeec089288c5c151379b51e2043d50a34bff3b98add4550e5765c9ae0a28e02`。冻结输入和运行时校验、Stage 1 逐字节回归、各阶段检查点与此相容；交付重生成和部分实现改动则有明文记录。最终清单是 **11-27 18:26:20 +08** 的快照；三个 Git 提交也都在正式 GPU 测量结束后。清单、Git 时间或单个 mtime 都不能独立证明运行期间绝无改动。

## 精确时间链

**时钟口径：表内全部为 2026 年 Asia/Shanghai（UTC+08:00）。** “mtime”用服务器 `stat().st_mtime_ns` 按 Unix epoch 明确转成 +08，不使用 Windows `LastWriteTimeUtc`，也不把本地镜像的写入时刻当服务器写入时刻。GPU 开始/结束来自尝试记录自身的 `started_at` / `gpu_finished_at`，Git 时间来自带偏移的 committer date。原始 ns 与转换结果见[逐项记录](cross_stage2_hashes.json)。

| 时间（+08） | 证据 | 已发生的事 |
|---|---|---|
| 11-26 15:40:24 | `history_initial_draft/protocol.json` mtime | 旧草案文件，并非正式 v2 的冻结。其 `spec` 虽已指向 v2，但不能代替完成正式 A。 |
| 11-26 15:40:36 → 15:41:08 → 15:41:11 | 草案模型日志首行、就绪记录、`history_initial_draft/summary_r1.json` mtime | GPU 快照、模型就绪、0 行汇总。详见下一节。 |
| 11-26 16:23:30 | `stage1_validation.json` mtime | Stage 1 前置通过：2240/2240；600 个补跑文件校验；交付字节匹配。 |
| 11-26 17:22:44、17:59:49 | `stage1_regression.json`、`estimator_checks.json` mtime | 先完成 K=4 原结果逐字节回归，再保存 K=7 合成检查。 |
| 11-26 18:02:34 | `protocol.json:4`（`frozen_at`），服务器 mtime 同秒 | 正式 v2 冻结；晚于验证，早于第一个正式 B 尝试。 |
| 11-26 18:03:07–18:03:08；18:06:00–18:15:10 | `checkpoints/B_mapping_failed.json`、`checkpoints/B.json`、`physical_B.json` | 第一次 B 的设备映射失败、0 单元；重启 B 写 24 单元，18:15:12 保存物理检查。 |
| 11-26 18:36:10、18:42:56；18:51:44–19:48:12 | `history_environment_blocked_20261126/checkpoints/`、`checkpoints/C.json` | 先有两次环境失败、0 单元；成功 C 新增 168 单元。 |
| 11-26 19:50:23 | `screening.json:156`、`:157`，文件 mtime | C 的 M 层 r=1 筛查 `S1=false`、`S2=false`；这是 D 放行前的描述性筛查，不是 G1′/G2′。 |
| 11-26 19:51:29–11-27 03:19:42；03:19:56 | `RESOURCE_LEDGER.json:40`、`:41`；`checkpoints/D.json` mtime | 三次 D 尝试分别提交 192、0、1056 单元。先 GPU 结束，后写最终检查点；M 层 `24+168+1248=1440` 个新增单元齐全。 |
| 11-27 03:22:54 | `baseline_M/gate.json` mtime；`:304`、`:377`、`:384` | E 前 **M-only** 门控已写：1440 偏移 + 240 原生，G1′ 通过（0.175754），主事件 E_contact 的 G2′ 通过。E 的先决条件是 G1′，不是 G2′。 |
| 11-27 03:43:48 | `checkpoints/E.json:8`、`:9`、`:92`、`:93`、`:94` | E 初试启动后因缺 `CUDA_DEVICE_ORDER` 阻断；0 单元、无 GPU samples，计 0.7069 秒。检查点 mtime 03:43:49。 |
| 11-27 03:56:08 | `E_decision.json` mtime；`:6`–`:9`、`:21`–`:27` | 书面 E 决策：D 完成、M 完整、G1′ 通过、协议相符；预估 33,597.26 秒，已记 29,965.68 秒，上限 90,000 秒。决策已计入前次 0 单元尝试。 |
| 11-27 04:27:39–16:18:42；16:23:44 | `RESOURCE_LEDGER.json:582`；`checkpoints/E_retry_6.json` mtime | 04:27:39 启动第一个有数据的重试；经六次重试最终提交 1920 单元。16:18:42 为 GPU 结束，16:23:44 为最终检查点写入。 |
| 11-27 16:30:33；16:31:35 | `results.json`、`gate.json`、`native_vs_offset.json`；`complete_grid_verified.json` mtime | M/F/S 全量分析文件写入，随后保存网格核验。并非 G1′ 在此时才首次可算；F/S 只作描述性扩展。 |
| 11-27 18:14:23 | Git `74b1830` | 名称为“Freeze Stage 2 offsets protocol”的提交晚于正式 GPU 结束及全量结果。 |
| 11-27 18:16:21 | `report.md`、`交付_第2段结论.md`、`RESOURCE_LEDGER.json/.md` mtime | 服务器交付报告与账本快照。 |
| 11-27 18:24:54、18:25:11 | Git `4212777`、`7043a8f` | 记录运行/分析及最终交付；这两个提交也都是事后归档。 |
| 11-27 18:26:20 | `numbers_check.json`、`stale_check.json`、`SHA256SUMS_stage2.txt` mtime | 核对与最终清单。清单 epoch 为 `1795775180675597185` ns；`results.json`、`gate.json` 分别是 `1795768233920136202`、`1795768233931136079` ns。 |

### 草案提前启动：原始证据与边界

- 当时记录在服务器已有项目根 `/srv/wam/data/WAMFailureRoutes/libero_spatial_action_consequence_20261116/`。`logs/model_3c7605e059a44d68a83c5cec471d312a.log:1` 的快照时刻为 15:40:36；`:272` 是全日志唯一一条 `@@RESULT@@`，内容为 `ready=true`。`qa/model_interface.json:3`、`:65`、`:68`、`:80` 记录同一就绪回复、RTX 4090、`2026-11-26T07:41:08.300281+00:00`（15:41:08 +08）和同一日志路径。这两份文件的 SHA-256 与字节数另记于[本次核验记录](cross_stage2_hashes.json)的 `draft_primary_not_in_manifest`，不混入 162 项分母。
- `stage2/history_initial_draft/run_offsets.py:239`–`:250` **先实例化 `runtime.Policy`，再进入候选循环**；按归档 `check_states.json` 的两状态与当时 `offset_manifest.json` 的 1440 条取交，r=1 命中 0 行。`:261`–`:263` 关闭模型并写汇总；`history_initial_draft/summary_r1.json:3` 为 `results: []`。这支持“实际启动模型，未见 offset 调用或提交轨迹”，不是只凭脚本猜测启动，也不等于从未占用 GPU。
- `specs/goal_headroom_stage2_offsets_20261126_v2.md:116`、`:120` 要求 GPU 启动前冻结，A 完成才进入 GPU。正式 `protocol.json:196`、`:197`、`build_protocol.py:106`、`:107` 及事后 `RESOURCE_LEDGER.json:1568`–`:1570` 均承认草案启动并保守补记 120 秒。只核实到设备型号，**草案独占/共享状态、物理 UUID、精确占用时长均未核实**。不能用此事认定事后挑结果，也不能称设备顺序零偏差。

## 前置、回归和代码身份

- `stage1_validation.json` 的 `repair_manifest=stage1/repair_checkpoint.json`、`repair_files_hash_verified=600`、`grid` 覆盖和冻结输入 hash 通过；它不是由 Stage 2 结果倒推出来的标签。
- `stage1_regression.json` 的 `candidate_count=4`、`runs=2240`，CPU 临时目录中重新生成 `results.json`、`gate.json`、`report.md`；三个文件的 reference/recomputed SHA 完全相同，均写有 `reference_unmodified=true` 和 `byte_equal=true`。
- `estimator_checks.json` 保存了 `K_c=7`、30 状态、8 次重复的四项合成检查，文件标 `pass=true`，并在冻结输入中。这说明记录中的检查实际生成在先，不表示这些检查足以排除所有估计器错误；其统计强度不是本份时间审计的判断依据。
- 本地现存文件逐项对应 `protocol.json:198`（35/35 `bound_files`）、`:235`（6/6 分析源码快照）和 `:243`（4/4 模型运行时源码）哈希。`common.py:74`、`run_offsets.py:167`、`resume_stage2_E.py:99` 分别核冻结输入、上游单元与运行时。原始 E 入口 `run_offsets.py:191`、`:224` 核 M 层 G1′、上游完成、预算等，但不读取 `E_decision.json`；重试入口 `resume_stage2_E.py:143` 起才显式检查该决策文件。所以“决策写前被技术上禁止任何 E 启动”并不成立。
- `74b1830` 确实改了 Stage 1 的六个分析/护栏脚本及状态文档，并加入 Stage 2 分析快照；不是“没有改代码”。这些脚本于 11-26 已做 K=4 回归并记录 SHA，在 11-27 才入 Git；不能倒写成“先提交、再回归”。`POST_FREEZE_CHANGES.md`、`execution_revision.sha256` 另记设备、恢复、计账、交付修订。上述证据支持已登记的改动与当前权威 Stage 1 三份输出一致，不是整个仓库始终未动的证明。

## 资源与设备审阅

| 项 | 证据与判断 |
|---|---|
| 总预算 | 18.568559/25 GPU h；`cap_pass=true`。将 `device_attempts` 与 `historical_failed_attempts` 各项秒数相加，再加 `historical_allowance.gpu_seconds=120`，可重得总数。不是 18.568559 小时的独占测量。 |
| B/C | 成功运行的 GPU UUID 均为 `GPU-1015daa5-64f9-e6c0-7154-2d06eef53dd9`，无既有 PID；新增 24+168 单元。早先 B 的映射失败、C 的两次环境失败都记入了秒数。 |
| D | 三次尝试分别提交 192、0、1056 单元。首次发现新 PID 后停止本任务；第二次缺 ImageMagick 库；第三次用 `GPU-a55d433d-a09a-7d56-4234-78cbe810e553` 完成剩余单元。被阻断前已提交的完整单元保留，不把它们重复计算。 |
| E | 初试及各重试新增数依次为 `0/1213/26/0/45/28/608`，共 1920。`E_retry_4`、`E_retry_5` 显式标记共享，分别提交 45、28 单元；启动余量分别为 11,942、11,933 MiB，要求余量 3,072 MiB；后续 PID 变化即停本任务。最后 608 单元为非共享。 |
| 共享授权 | 用户原始任务“GPU 使用原则”明确允许在核对同卡、峰值后仍有余量、不影响他人且留账时共享；不是从草案标题推定授权。账本有既有进程、UUID、显存与中断信息，未见本任务终止他人进程的证据。没有独立测量其他任务延迟，不能据此保证其性能毫无波动。 |

## 影响与剩余风险

- **可确认：** 正式协议与双端清单相符；阶段账本及完成检查报告 3360 个新偏移单元、另复用 560 个原生单元；Stage 1 前置与三文件逐字节回归通过。原始 HDF5 未由本审计重读；这不是独立的 3920 份轨迹语义验证。
- **必须披露的两次顺序偏差：** A 前草案实际加载过 GPU 模型；E 的一次 0 单元尝试早于书面 `E_decision`。没有发现两次提前动作产生供挑选的偏移结果。不要把它们写成“全程先批准、再启动”。
- **关于事后改写：** 记录与“正式测量按同一冻结协议执行、M 层先放行 E”相容，未发现利用 E 结果倒填门控或偷换冻结输入的证据。最终报告/清单本来就是事后产物，文件时间可改、Git 提交也不是事前时间戳；没有不可变历史日志足以排除所有事后改写。

## 证据路径

- 本地 Stage 2：`outputs/headroom_event_chain_20261123/stage2/`
- 服务器 Stage 2：`/srv/wam/data/WAMFailureRoutes/headroom_event_chain_20261123/stage2/`
- 共享/资源账本：`stage2/RESOURCE_LEDGER.json`、`stage2/RESOURCE_LEDGER.md`
- 协议及绑定：`stage2/protocol.json`、`stage2/protocol.sha256`
- 前置/回归：`stage2/stage1_validation.json`、`stage2/stage1_regression.json`、`stage2/estimator_checks.json`
- 阶段门控：`stage2/physical_B.json`、`stage2/screening.json`、`stage2/baseline_M/gate.json`、`stage2/E_decision.json`、`stage2/gate.json`
- 运行检查点：`stage2/checkpoints/`、`stage2/resource_preflight_*.json`、`stage2/resource_scan_*.json`、`stage2/launch_logs/`
- 两端 162 项交付清单：`stage2/SHA256SUMS_stage2.txt`，条目相对实验链根（不是相对 `stage2/`）。
- 本次审计的完整双端校验：[cross_stage2_hashes.json](cross_stage2_hashes.json)，与本报告同目录。旧缓存只有 18 项摘录，未用作本审计的逐件清单。
