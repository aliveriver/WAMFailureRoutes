# LIBERO-Plus 工程可行性复核（2026-11-26）

## 决策

**可以在每个新变体内部建立同一起点、重放同一前缀，再比较 A/B；不能保持原 Spatial 状态不动、同时声称已经施加了官方场景或机器人初态扰动。** 两类变体改变的是实验起点，不是动作块本身。建议先准备 `libero_goal` 的 `Objects Layout / level`（移位、物体清单未变），机器人初态暂缓；`libero_10` 可作为之后的跨任务验证，不是已经证明有更大选择空间。原生候选是否更多样、事件能否预测价值、闭环是否改善，都未被这份资产核查检验。

范围：只读 SSH 核查 `/srv/wam/user/LIBERO-plus`（下称 `S`，HEAD `ce59d7eb5b5d5ac20b922f4c11769b0da870113d`）、CureWM 的 Cosmos 策略源代码，以及本地 WAM 恢复代码；未执行仿真、采数、GPU 或打开正式 test，未加载执行 pickle。

## 已核对的资源与变体

下表按 `S/liberoplus/liberoplus/benchmark/task_classification.json` 逐条统计（SHA-256 `b1673038ec7be57a4990197028a5769c8a665095214d536ac2a6c2f443f6da97`）；四个套件全部名称与同目录 `libero_suite_task_map.py` 的第 `id-1` 项对应。数的是**变体名，不是独立分支、混合状态或轨迹**。下文未加前缀的 Plus 源码路径相对 `S/liberoplus/liberoplus/`。

| 套件 | Objects Layout（add / level） | Robot Initial States | 七类合计 |
|---|---:|---:|---:|
| `libero_spatial` | 385（208 / 177） | 350 | 2,402 |
| `libero_goal` | 425（240 / 185） | 409 | 2,591 |
| `libero_10` | 312（173 / 139） | 393 | 2,519 |
| `libero_object` | 403（208 / 195） | 398 | 2,518 |

**实际在盘**：布局 1,525/1,525 各有非空 `bddl_files/<suite>/<variant>.bddl` 和 `init_files/libero_newobj/<suite>/<variant>.pruned_init`。机器人 1,550/1,550 个名字都符合 `<base>_view_0_0_100_0_0_initstate_N`；它们不各有同名 BDDL/初态，实际回到四套件各 10 个 base，40/40 个 base 的 BDDL 与 `init_files/<suite>/<base>.pruned_init` 都在。Goal 和 10 的这两类合计 1,539 个名字，不是 1,539 套变体演示。

**资源数字的来源**：本轮对 `S/liberoplus/liberoplus/assets/` 用不跟随符号链接的目录遍历重数，得 **448,799 个常规文件，8,953,192,654 字节，0 符号链接、0 遍历错误**。这与旧 `S/.deployment/assets-manifest.json` 的解包记录一致；其中 ZIP 哈希 `96764a4bfbdaea98d4411598caeab235458318fe0f549611b93d1a323027b3cf` 是旧记录，不是本次对 ZIP 或全部资产字节重算，文件数/大小一致也不保证每个网格能加载。配置指定的 `S/liberoplus/datasets/` 当前**只有** `libero_spatial/`，内有 10 个 `*_demo.hdf5`；本轮仅读目录。另 `/srv/wam/data/WAMFailureRoutes/legacy_curewm/data/source/` 有 6 个与 Goal base 同名的历史 `*_demo.hdf5`，不能算完整 Goal 套件、更不是 Plus 匹配变体的 XML/演示。不能据此假定 Goal/10 有可供原 Spatial loader 使用的成套演示。

## 物体布局：同目标不代表同场景

- **逐项比对而非从名字推断**：给每个布局名匹配该套件最长的 base 任务名前缀；以括号配平提取 BDDL 字段，对括号与词元按原顺序、小写、忽略空白比较。`:goal`、`:obj_of_interest` 和 `:language` 各自都是 **1,525/1,525** 匹配；原样比较 `:language` 的字段文本只 **312/1,525** 相同。`:objects` 匹配的是 **696/696 个 level**，**0/829 个 add**。例如 `open_the_middle_drawer_of_the_cabinet_add_10.bddl` 新增两只酸奶盒，`*_moved_level1_sample3.bddl` 相对 base 改动放置区域范围。这里只比较声明，并未证明渲染、接触、相机观测或模型收到的提示词等价。
- **状态形状**：用 ZIP 与 `pickletools` 提取形状元数据、不反序列化。具体到 Goal 的三个文件：`init_files/libero_goal/open_the_middle_drawer_of_the_cabinet.pruned_init` 是 **(50, 79)**；`init_files/libero_newobj/libero_goal/open_the_middle_drawer_of_the_cabinet_add_10.pruned_init` 是 **(105,)**；同变体目录下 `open_the_middle_drawer_of_the_cabinet_moved_level1_sample1.pruned_init` 是 **(79,)**。全部 **829/829 add** 的末维大于各自 base；**696/696 level** 的末维等于 base，但本身是单向量，绝非 50 份独立初态。官方 Plus `benchmark/__init__.py:226-245` 对两类布局变体读各自文件，并 `reshape(1,-1)`；相同末维不代表状态内容或关节顺序相同。
- **任务语义要重写**：现有 `controlled_common.py:429` 取 `:obj_of_interest` 第一项加 `_main` 当刚体。Goal 的开中层抽屉给的是 `wooden_cabinet_1_middle_region`（区域，不是要搬起的碗）；`libero_10` 的微波炉任务有 `In(mug, region)` **且** `Close(microwave)`。应为每个入选任务预先绑定物体/关节/区域/子目标、事件方向和时段，与终局成功分开，不能照搬“抓、抬、持、落”。

## 机器人初态：可能被自己的恢复流程消除

1. Plus 的 `envs/env_wrapper.py:204-228` 从虚拟路径解析 `N`，剥回 base BDDL，将 `Panda` 改成 `PandaN`，场景再映射为 `MountedPandaN` / `OnTheGroundPandaN`。本类 1,550 项相机参数都是 `(0,0,100,0,0)`（缩放 1），无噪声后缀，**不是相机扰动**。两系列源码各有编号 1–500 的 500 种不同七维 `init_qpos`。实际 `fresh reset` 选哪一类、写入何值应按模型核验，不以任务名代替测量。
2. Plus 的 `benchmark/__init__.py:198-205` 为 `_view_...` 去掉整个虚拟后缀，取**同一个 base 初态文件**（不是按 `N` 取一组新关节值）。`env_wrapper.py:371-389` 的 `set_init_state` 整体写 flattened state；部署的 robosuite `utils/binding_utils.py:224-241,1157-1169` 明确覆盖 `time`、**全部** `qpos`、`qvel`，不保留 `reset()` 刚写入的七关节。如果 base 和变体加载同一行，则这一步两者的七关节坐标会被写成同一值。之后控制器等内部状态及 settling 是否又产生差异，**未实测**。直接套 API 很可能把 intended pose 扰动变成无效处理，不能先算作通过。
3. 要区分三个入口。服务器 `/srv/wam/code/CureWM/third_party/cosmos-policy/cosmos_policy/experiments/robot/libero/` 下的**原版 Cosmos runner** `run_libero_eval.py:126,308,357,667,680` 导入 `libero.libero.benchmark`（`from libero.libero import benchmark`），默认取 `task_suite.get_task_init_states(task_id)[episode_idx]`，`reset()` 后 `set_init_state(initial_state)`；同目录 `libero_utils.py:23-36` 的 `get_libero_env` 导入 `libero.libero.envs`、只构造环境并设 seed，不保存变体七关节。**不是**这份 runner 显式调用 Plus；本轮未运行也未证明存在运行时别名。**Plus** 代码命名空间是 `liberoplus.liberoplus`；**本项目 WAM** 的 `controlled_runtime.py:132-183` 虽显式导入 Plus 的 `OffScreenRenderEnv`，却以 `source_xml` 从 HDF5 演示取 XML 和 `states[0]`，不是自动按 Plus 名字装入变体初态。
4. 还要锁住策略输入文本：Plus `benchmark/__init__.py:46-56` 在非 `_language_` 名称上从文件名生成 `Task.language`，Cosmos `get_libero_env` 返回该属性；WAM 当前 `controlled_runtime.py:251,346,364` 对任务 ID 做 `replace('_',' ')`。直接传完整 variant ID 会把 `add`、`level` 或 `initstate` 后缀暴露给模型。应按 base BDDL 的固定指令取值，给 base/variant 两侧实际策略输入分别留哈希并要求一致。

## 与现有恢复链的兼容性

本地 `controlled_runtime.py:new_environment/replay_start` 是**新环境 + 原场景 XML + 原完整初态 + 相同 settling + 逐步重放已记动作**，不是复制 `qpos` 即可回到同一决策点。Plus 的 `envs/bddl_base_domain.py:736-778` 会把可动物体位置写入关节，但固定装置写到 `sim.model.body_pos/body_quat`，后者不在 flattened state 里。把 base 演示 `model_file/states[0]` 注入变体，可能丢掉夹具位姿、删除/错配新物体，甚至维度已不符；`shape` 相同不能作为兼容证据。

**需要新 source manifest、构造器、恢复证明，不能修改老产物。** 锁定变体的虚拟入口与真实 BDDL、场景 XML/资产、模型体与关节布置、夹具位置和朝向、实际初态文件/行/向量、机器人/相机配置和固定任务指令；为每个变体单独记录初始化稳定动作（settling）、前缀与观测历史、模型动作队列/种子与随机数状态、控制器/夹爪/时钟。在同一变体内重放这段历史，匹配物理轨迹和分支起点，再让 A/B 共用。可借鉴 `controlled_runtime.py:116-128,279-300`、`controlled_restore.py` 的逐步物理/控制器和相机容差检查；不要当成已验证可在 Plus 全部变体重用。如果另行设计“保留变体手臂 qpos、合并 base 场景其余状态”的构造器，须声明为**自定义协议**、按关节身份匹配，并与基准实现分开报告。

## 验收分两步

**现在能做的 CPU 静态检查（不仿真）**：已有变体/资产清点、BDDL 分字段对比、初态形状及源码调用链。准备阶段可再对入选任务逐件登记 XML/网格哈希、任务事件与物体/关节绑定、封存独立 source 与变体划分和基准策略输入；相邻 layout、同一 base source 等不能当作独立重复。静态检查不证明 XML 已成功编译、几何可达、事件不饱和或恢复确定。

**以后仅在另行授权后做的开发环境验证（本次未运行，不是“GPU 前静态检查”）**：先选一个 Goal `level` 及同 base，对旧/新位置、场景模型、可动物体与固定夹具同时验收；再选一个 robot `N` 与不带后缀的同 base，固定起始行、其余随机源与控制。对 `fresh reset`、`set_init_state` 后、相同 settling 后分别记录七个关节名和 `qpos`（弧度）、逐关节差/最大绝对差及相对预期 `init_qpos` 的误差；比较固定主相机外参/内参、腕相机相对末端标定与无噪声配置（腕相机世界位姿随手臂变化是正常现象）。若扰动在决策前消失，或差异只来自控制器/相机而非预先定义的机器人姿态，**该构造器不通过，不以这些行训练或声称比较了机器人初态**。两类都必须验证 `len(flat)=1+nq+nv`（部署版本 `na=0`）、当前任务的目标对象/夹具存在、A/B 独立新进程重放后同状态同历史、控制器/物理严格一致且双相机在冻结容差内。端到端闭环与学习增益是后续另一个问题；加载成功也不能代替这些检验。
