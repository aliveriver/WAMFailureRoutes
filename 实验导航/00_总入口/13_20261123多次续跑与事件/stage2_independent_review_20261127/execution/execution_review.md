# Stage 2 的机器人仿真执行与数据链路复核（2026-11-27）

**结论：偏移首块确实进入了记录的仿真，后续用的是冻结策略的实际动作输出。** 3,360 条新增轨迹、560 条原生 slot 0、70 份源 r=0 都以实际 HDF5 字节重新计算了 SHA-256，不是把交付表和检查表互相对照。33,936 个续跑动作块全部能追到未重复使用的带种子模型查询及其输出文件，含最后一个非整块的截断执行。没有发现用结果标签合成候选或冒充续跑的证据。这是 LIBERO 仿真留档的独立一致性核验，**不是新做硬件实验、重放仿真或独立再做模型推理**，也不能从同一生产系统的文件给出防篡改证明。

## 实际核对了什么

| 问题 | 独立证据 | 结果 / 限制 |
|---|---|---|
| 网格是否是完整集合 | 按协议 70 态、6 偏移、8 列构造磁盘集合，核 `runs/` 的所有文件，按 B/C/D/E 全部 checkpoint 逐格比路径、字节数和哈希 | 3,360 对 HDF5/sidecar，无额外文件；3,360/3,360 与 checkpoint 匹配。另有 560/560 原生文件哈希和字节数正确。其中 4 份 Stage 1 sidecar 用 `runs/…` 相对于 `stage1/`，不是绝对路径；以 Stage 1 为基准均可解析，没有丢数据。 |
| 首块加的是哪个动作 | 按每个冻结状态回到非 test 分区的 r=0 原始 HDF5，读真实 `executed_actions`，对照 Stage 1 中间 NPZ，用协议 κ 和预注册的正负轴独立重建，不导入生产 `offsets.py` | 70/70 个 r=0 原件、70/70 块、41 个独立来源前缀；3,360/3,360 个 `[16,7]` 偏移精确等于 `clip(native + delta,-1,1)`。旋转/夹爪未改；`actions/full_executed[:16]` 逐位匹配，`model_input/actions` 为一致的 float32，完整执行命令有限且在 [-1,1]。 |
| 是否同起点、同历史 | 核冻结来源/任务/决策时刻、prefix NPZ 哈希；用 `actions/prefix` 和保存的 `sim_states[decision]` 核每个实际起点；再和同状态同列 slot 0 核物理字段与策略起始观测 | 3,360/3,360 的 prefix、起点 `sim_state` 与历史回放一致；`sim_state/proprio/object_pose/finger_contacts/controller_json` 五字段和策略起始双相机均与对应 Stage 1 slot 0 相同。3,360 偏移和 560 原生的 `t_plus_16` 四个数值物理字段都等于对应逐帧真值。 |
| 是否有真实续策略响应 | 用每次写成 HDF5 的时间、worker、种子序列和任务语言映射回该 worker 的有序 `logs/model_queries.jsonl`；只认可无重复占用且种子/文本相符的查询；打开每次请求指向的输出 NPZ，计算 SHA，核 `raw→clip→executed` 与 HDF5 的执行切片 | 3,360/3,360 条轨迹、9 份有记录的 worker 日志、33,936/33,936 条查询均一一对应，日志中无遗漏/未消费查询。每个请求的 `seed` 都按 `(source_group,decision_step,absolute_step,r)` 重算，无 slot；同列七个候选共用随机种子，但输入状态可以随首块改变。检查每份输出字节，不是仅按 seed 在候选库里猜输出。 |
| 模型看到了哪些字段 | 每状态取 slot 1/r1 的**首次续查询**，比真实 NPZ 的 SHA、字段名和内容与 HDF5 frame 16 对应记录 | 70/70（M30、F8、S32；10 任务）只有主/腕相机和 proprio，逐字节相同；请求另含已知任务语言和种子。**70 次是输入样本，33,936 次是输出全量，不能混写。** 生产代码未把 `success`/事件传给策略，亦未根据当条轨迹早期成功而跳过后续时域。 |

**限定“同起点”**：历史 r=0 和 Stage 1 的新恢复不能完全混称。以各态的 r=1 slot 0 对照 r=0：70/70 个 `sim_state[0]` 相同，但 13/70 个状态（4 M、9 S）`proprio[0]` 不逐位相同，双相机的组合核对也只有 57/70 完全相同。proprio 混合量纲分量的最大绝对差为 0.000433524，不能当作米。它不破坏偏移与**同列 Stage 1**的配对；它限制了对旧 r=0 精确观测复现及分层可迁移性的说法。

## B 门与时序：哪些“逐位相同”是真的

- 两个冻结 M 检查状态、六方向、两列，24/24 条相对同列 slot 0 的第 16 步有符号位移均在 [3.5,6.5] cm。按机器人基座轴投影中位数 **5.4893831 cm**，最小/最大 **5.07576/5.63154 cm**；按 x/y/z 分别为 5.54234 / 5.09558 / 5.49107 cm。若改算欧氏长度则中位数为 5.49119 cm，不是报告的定义。
- r=1/2 的 12 对在 frame 0..16 的**五个物理字段**及前 16 条动作、success、done、returned_done 均逐位相同。主相机 12/12；腕相机 **11/12**：`state_f12b07a5c2e04f8eb8b903e3621b5bf9` 的 `+x` 在 frame 6 有 **3 个通道**差 1 级。不是 frame 16 或第一次独立续策略的输入差异；也不能说所有图像逐位确定。frame 16 后，12/12 对在五物理字段、两相机、动作序列上均出现差异；但仅 7/12 对 `success` 逐步序列不同，`done` 无一改变。没有“每对都改变最终成败”的结论。
- 原阶段 B 实现只少量抽状态。另取每个新 `(state,slot)` 的 r=1 看**不参与门控的事后外推检查**：344/420（81.9%）落在预注册厘米窗口；M 142/180（中位 5.085 cm，范围 0.010–8.104），F 45/48（中位 5.010），S 157/192（中位 4.884，最小 −0.092）。5 cm 是构造目标，**不是每个动作实际移动的距离**。这不撤销两状态 B 门。
- 上海时间 11-26：冻结协议写盘 18:02:34；成功的 B checkpoint 18:06:00–18:15:10，B 物理结果 mtime 18:15:12；成功的 C checkpoint 18:51:44–19:48:12，筛查 mtime 19:50:23；D 19:51:29 启动。B/C 分别新增 24/168，D 新增 1,248。该顺序支持“先物理检查、后筛查”；mtime 不是带签名的访问记录，不能证明当时无人看到过由模拟器自动落盘的标签。

## 原验收的盲点与影响

1. `stage2/validate_stage2_complete.py:12` 定义的 `PHYSICAL` 不含图像，`stage2/run_offsets.py:66`、`stage2/physical_checks.py:22` 只对该集合做起点/前缀相等判断。与冻结的**物理**门一致，不足以支持“所有记录字段或像素逐位一致”；本次实查发现了上述一处腕图量化差，未见 B 失败。
2. `stage2/validate_stage2_complete.py:130` 起部分检查只比帧数或形状，`:143` 对模型输入只查字段存在，`:74` 验原生 slot 0 并不全文件复算 SHA。`stage2/numbers_check.py:257` 比较两份 grid JSON，本身也不是原始数据复算。因此原验收绿灯不能替代“输入确实对应这个状态/续动作来自这个模型输出”。本次补查首块、前缀、五物理起点、双相机起点、四项第16帧物理值、实际文件哈希与全部模型输出，未发现导致测量失效的错位。
3. `stage2/run_offsets.py:47` 起首块来自冻结 NPZ；`:57` 调 `controlled_runtime.py:280` 重建并重放历史；`:84` 起只有从相对第 16 步开始的每 16 步才查询策略，`:92` 调 `env.step`，`:95` 在步后读 `env.check_success()`，随后写完整逐步字段。`controlled_model.py:41` 限定三种观测，`:46` 调冻结 Cosmos（5 去噪步），`:65` 写动作输出；`resume_stage2_D.py:167` / `resume_stage2_E.py:314` 续跑仍调用同一模拟函数。**首块无需新推理**是实验设计，不是跳过续策略；新候选也不是“由预测事件主动设计”。分层使用已知原生 r=0，C/E 计划性使用聚合结果决定是否续做：不可当作对盲样本的独立验证。回放用的是模拟器关节/物体和双相机，不是实物机器人或学习控制器的闭环策略对比。

## 复算

[独立脚本](audit_stage2_execution.py) 与 [完整审计结果](execution_results.json)。脚本不导入项目执行/统计代码；从服务器只读调 HDF5、NPZ、JSON/JSONL，以单进程依次读取固定的四个非 test 分区。读哈希字节数为新增 HDF5 19,838,014,421、原生复用 3,307,962,340、r=0 源 432,521,447。`counts` 每项 `[相符数,应检数]`；`post_different` 表示该字段确实**不同**的对数，不是质量合格率。

```powershell
$code = Get-Content -Raw -Encoding UTF8 .\outputs\stage2_independent_review_20261127\execution\audit_stage2_execution.py
$code | ssh -o BatchMode=yes server.example.invalid 'OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 ionice -c3 nice -n 10 /srv/wam/code/WAMFailureRoutes/.venv/bin/python -B -'
```

文中 `stage2/` 源码行号相对于 `outputs/headroom_event_chain_20261123/`；服务器数据根为 `/srv/wam/data/WAMFailureRoutes/headroom_event_chain_20261123`，模型运行脚本在 `/srv/wam/code/WAMFailureRoutes`。本次未创建服务器文件，未启动仿真/GPU，未查看正式 test 或修改历史产物。
