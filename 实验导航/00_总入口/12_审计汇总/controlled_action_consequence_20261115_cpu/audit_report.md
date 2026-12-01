当前状态为 BLOCKED。168 条候选形成 42 个完整四候选状态，异结果仅来自 1 个关联组、2 个状态和 6 个无序配对，独立来源不足以支持开发区 gate。按当前 group 分布重复抽取时，80 个 group 的当前 native candidate 与固定分支点规则预期约 9.931 个异结果状态和 4.965 个异结果组，低于协议要求的 40 个状态、16 个组以及每任务 8 个组。
当前 native candidate 和固定分支点设置在现有证据下没有达到开发区 gate 的可复核可能性。当前 `consequence_difference=1.0` 的分母为 2 个异结果状态，且这两个状态来自 1 个关联组，因此只能作为小样本描述性结果。旧 `metadata_structure=0.5` 是 `controlled_audit.py` 对每个异结果配对固定写入的平局值，不是真实基线。
原始数据重算得到 `put_the_bowl_on_the_plate` 候选数为 80、失败候选为 10，`put_the_cream_cheese_in_the_bowl` 候选数为 88、失败候选为 0。全部 10 条失败都来自 `put_the_bowl_on_the_plate/demo_40`。`put_the_cream_cheese_in_the_bowl` 为 88/88 成功。状态模式为 39 个全成功、2 个异结果、1 个全失败。
原始 HDF5 的所有候选终止原因均为 `horizon`。逐步 `truth/success`、`truth/done`、`truth/returned_done`、控制器 JSON、接触布尔轨迹和物体位姿存在。碰撞、掉落、抓取事件、放置事件、接触时刻、控制器结构化状态和逐步 `check_success` 字段缺失，因此这些结论不能从当前原始字段计算。
协议读取到的分支点为 [16, 48, 80, 112]，动作块为 16×7，总组目标为每任务 40 个，当前 pilot 仅有 16 个观察关联组。与当前候选 identity 绑定的 prefix collection 中，`prefix_already_successful` 为 20 个。未绑定的历史 collection ['72ebb09a4048901571ad5f53b7665faaf65342100917cfab8ae617c2ebbb760e'] 中存在 22 个同名排除项，因此旧复审的 22 不能作为当前候选包的计数。
evidence mapping error found。旧 gate 的 restoration 条目引用了 independent_recount.json，修正映射指向 restoration.json 和 independent_restoration_files.json。旧 gate 文件未被改写。
下一步只能先重新决定协议，不能继续按当前协议直接进行全量采集。

## 关键清点

候选总数 168，完整状态 42，无序配对 252，异结果配对 6，含异结果关联组 1。分支点可用数量见 counts_by_decision_step.csv。

## 独立来源

异结果状态数和异结果来源数分别为 2 与 1。按 task、demo、association/group、decision step、candidate slot、seed 和 source file 的拆分见 source_independence.json。source file 同时区分 raw candidate HDF5 文件和 source demo HDF5 文件。

## DINO 证据

重复噪声使用 42 个状态，每状态 2 次，Q99 为 0.0，计算方式为线性插值 quantile。异结果状态为 2 个，其中 2 个高于 Q99。`consequence_difference=1.0` 的分母为 2 个状态。

## 元数据基线

真实基线以候选终局 success/failure 为标签，使用 leave-one-group-out、leave-one-demo-out 和按任务分层的 80/20 划分。主基线不含 group ID，group ID 仅作为泄露压力测试。demo-only 结果必须结合 leave-one-demo-out 阅读，因为当前失败集中在一个 demo。完整数值见 metadata_baselines.json。

## 产出估算

projection 使用观察到的关联组有放回抽样和 2000 次重复。当前观察到的异结果状态率为 0.047619，关联组率为 0.062500。所有选择规则仅使用协议已知的 task、group、decision step 和前缀可用性字段，未用后续标签选择分支。

## 审计边界

服务器输出目录为 /srv/wam/data/WAMFailureRoutes/audits/controlled_action_consequence_20261115_cpu。服务器仓库 commit SHA 为 d9c1b1f88387fbec39f1cb93fe12d22cb7bd5056。使用命令为 `CONTROLLED_AUDIT_SERVER_COMMIT=d9c1b1f88387fbec39f1cb93fe12d22cb7bd5056 /srv/wam/user/.local/bin/uv run --offline --no-project python controlled_cpu_audit.py --repo /srv/wam/code/WAMFailureRoutes --data-root /srv/wam/data/WAMFailureRoutes/controlled_action_consequence_20261115 --output-dir /srv/wam/data/WAMFailureRoutes/audits/controlled_action_consequence_20261115_cpu`。本审计没有启动 GPU、训练、采样或下载，没有修改原协议、历史仓库、历史数据、原始 HDF5 或旧 QA 文件。
