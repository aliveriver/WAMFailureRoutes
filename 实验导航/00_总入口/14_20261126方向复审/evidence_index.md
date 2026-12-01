# 历史总账证据索引：本地与服务器（2026-11-26）

对照 [实验总账](experiment_history.md) 中按出现顺序排列的 **32 处 Markdown 链接**；第 12、14 处是同一份，故有 **31 个不同文件**。本地 31/31 均存在；15 个在指定服务器项目目录找到了 **SHA-256 完全相同**的普通文件，另外 16 个未找到同版。表中的短哈希是本地文件 SHA-256 的前 12 位；核对使用完整哈希。未用正式 test、raw 或 `stage1/runs`，未展开历史压缩包或同步原件。**「未找到」表示指定服务器路径/可读项目文档内未找到同版，以本地为准，不表示实验未做。**

## 路径怎么读

- 本地仓库 `L=LOCAL_WORKSPACE`。表里普通路径从 `L/outputs/` 起算；标 `L/prompts/` 的从仓库根起算。`LO` 是本地 `outputs/libero_spatial_action_consequence_20261116`；`LH` 是本地 `outputs/headroom_event_chain_20261123`。
- 登入 `server.example.invalid` 后，可先在 shell 定义：

```sh
P=/srv/wam/data/WAMFailureRoutes
N="$P/实验导航/00_总入口"
R=/srv/wam/code/WAMFailureRoutes
C=/srv/wam/code/CureWM
S=/srv/wam/user/LIBERO-plus
X="$P/libero_spatial_action_consequence_20261116/revision_20261118"
H="$P/headroom_event_chain_20261123"
```

`$P` 的英文实验目录沿用兼容链接，`readlink -f "$P/…"` 可得到物理目录。例如 `controlled_action_consequence_20261115` → `$N/07_受控原生候选与历史失败`，`libero_spatial_action_consequence_20261116` → `$N/08_LIBERO-Spatial当前数据`，`audits` → `$N/12_审计汇总`。`$H` 本身是物理目录，`$N/13_20261123多次续跑与事件` 反向指向它。远端 `$R` 是代码仓库，**没有**可按本地相对路径照抄的 `$R/outputs/`。

## 一、在服务器能读到相同版本（15 个文件）

| 总账链接 # | 本地文件 | 服务器上的同版文件 | SHA 前缀 |
|---|---|---|---|
| 1 | `controlled_action_consequence_20261115/inventory/experiments_inventory.md` | `$P/controlled_action_consequence_20261115/inventory/experiments_inventory.md` | `5cf7c031e533` |
| 3 | `frozen_consequence_20261109/report.md` | `$P/frozen_consequence_20261109/report.md` | `7df248538989` |
| 4 | `frozen_consequence_20261109/independent_review/REVIEW.md` | `$P/frozen_consequence_20261109/independent_review/REVIEW.md` | `d9c133e48938` |
| 5 | `task_local_evidence_20261109/report.md` | `$P/task_local_evidence_20261109/report.md` | `9803437e7ce1` |
| 6 | `action_consequence_generation_20261110/report.md` | `$P/action_consequence_generation_20261110/report.md` | `86fba43474ae` |
| 7 | `offline_audit_20261112/report.md` | `$P/offline_audit_20261112/report.md` | `a5ad071096bc` |
| 8 | `identifiability_audit_20261114/REVIEW.md` | `$P/identifiability_audit_20261114/REVIEW.md` | `e9f55846f0d8` |
| 10 | `controlled_action_consequence_20261115_cpu_audit/audit_report.md` | **`$P/audits/controlled_action_consequence_20261115_cpu/audit_report.md`** | `2c9c6255a38b` |
| 12、14 | `LO/revision_20261118/delivery_20261119/DELIVERY.md` | `$X/delivery_20261119/DELIVERY.md` 与 `$X/DELIVERY.md` **两处均同版** | `39b79681676c` |
| 13 | `LO/STATUS.md` | `$P/libero_spatial_action_consequence_20261116/STATUS.md`（旧 pilot，不是扩展定稿） | `0136a17c44f6` |
| 15 | `LO/revision_20261120/directory_first_cpu_20261120_r6/cpu_diagnosis_report.md` | **`$X/directory_first_cpu_20261120_r6/cpu_diagnosis_report.md`**（服务器父层是 `revision_20261118`） | `6cf813978afb` |
| 16 | `LO/proposal_diversity_cpu/20261120T102100Z/report.md` | **`$X/proposal_diversity_cpu/20261120T102100Z/report.md`**（服务器多一层 `revision_20261118`） | `d9454bfbcbb3` |
| 24 | `LH/stage0/estimands.md` | `$H/stage0/estimands.md` | `b104f8408d88` |
| 27 | `LH/stage1/交付_第1段结论_v2.md` | `$H/stage1/交付_第1段结论_v2.md` | `b02f3765c82b` |
| 28 | `LH/stage1/repair_comparison.md` | `$H/stage1/repair_comparison.md` | `cd6450a98d47` |

## 二、指定服务器路径未找到同版，以本地为准（16 个文件）

右列只做导航，不将相关数据、早期版本或其他摘要充作原件。

| 总账链接 # | 本地文件 | SHA 前缀 | 服务器可查的关联证据或差异 |
|---|---|---|---|
| 2 | `acceptance_review/REVIEW.md` | `fe6b5353217c` | `$P/pixel_generation_20261108/README.md`、`summary.json`、`delivery.json` 是上游说明/指标，不是该独立验收。 |
| 9 | `controlled_action_consequence_20261116_adjudication/decision.md` | `5c488fa84623` | `$P/controlled_action_consequence_20261115/qa/` 和上表 #10 是原 pilot 与早期 CPU 审计；**不是**后来的最终裁定，冲突以 #9 为准。 |
| 11 | `public_branch_dataset_review_20261116/review.md` | `cb4ef8316f60` | `$X/directory_first_cpu_20261120_r6/public_dataset_review.md`（`5e16093d73d8`）也认为公开分支集不宜替代主集，但这份是后来的 CPU 摘要、**内容不同**。 |
| 17 | `carry_event_blind_audit_20261120/report.md` | `6f3e6d909374` | 本地盲审文稿；#16 的候选多样性报告不是携带标注。 |
| 18 | `carry_event_server_readonly_20261120T2137Z/report.md` | `41b7a9e4e61c` | “server_readonly”说明真值取自远端，只读读取≠报告写在服务器。 |
| 19 | `carry_geometry_contact_comparison_20261120T2145Z/report.md` | `853c460d72e0` | 几何核查文稿未找到同版。 |
| 20 | `physical_divergence_comovement_proxy_audit_20261120T221136Z/report.md` | `9590fc2cc3c6` | 本地代理审计，必须同时读 #21–22。 |
| 21 | `physical_divergence_comovement_proxy_audit_20261120T221136Z/ERRATA_20261123.md` | `f47f0b3d5044` | 物理审计勘误：发现集同结果物理分叉是 **60/67**，不是 60/93。 |
| 22 | `L/prompts/independent_review_session_summary_20261123.ERRATA.md` | `18984a90c60e` | 会话勘误，不能由远端代码仓库的旧 prompts 代替。 |
| 23 | `LH/stage0/report.md` | `4072bc67d6ca` | `$H/stage0/baseline.json`、`$H/stage0/events/threshold_scan.json`；同版冻结定义见 #24。 |
| 25 | `LH/stage1a/report.md` | `368b279406db` | 远端无 `$H/stage1a/`；`$H/stage1/stage1a_checks.json`、`stage1a_r0_drift.json` 才是对应工程汇总。 |
| 26 | `LH/stage1b/report.md` | `2a69501a0026` | 远端无 `$H/stage1b/`；可查 `$H/stage1/pilot.json`、`pilot_gate.json`。同目录 `pilot_report.md`（`d3400fb27f61`）页首写 349 条/37 态/K=4，**不是**本地 1b 定稿的 240 条/20 态/3 列。 |
| 29 | `LH/stage2/PREP_action_scale.md` | `8fa5906dcff8` | `$H/stage2/action_to_metres.json`、`offsets_manifest.json` 是刻度/清单；`history_initial_draft/{protocol,offset_manifest,summary_r1}.json` 是后续初稿，非偏移实验结果。 |
| 30 | `LH/stage3/PREP_query_reuse.md` | `e285a29e118e` | `$H/stage3/query_record_audit.json` 是查询字段汇总，非这份文字说明。 |
| 31 | `L/prompts/goal_headroom_event_stability_chain_20261123.md` | `5118ce3f25e6` | `$H/stage0/estimands.md` 和 `$H/stage1/protocol.json` 只是其中阶段的定义，非四段原协议。 |
| 32 | `L/prompts/independent_review_action_consequences.md` | `05c0b5680d6e` | 本地既有复审提议；在 `$R/prompts/` 未找到同版。 |

## 三、总账中以行内代码引用的上游资料

- **10 月部署/早期三环**：仿真记录 `$S/DEPLOYMENT.md`；CureWM 的研究记录 `$C/RESEARCH.md`（`7d8525bbabed`）。产物入口 `$P/legacy_curewm/README.md`；总账点名的 `outputs/{03_before_after,train_smoke_cure_pretrained,diagnosis_pilot_frozen,diagnosis_revision,diagnosis_full,readout_transfer,closed_loop}` 在这个历史数据根下。不要把 CureWM 研究记录与 WAM 代码根同名文件混读。
- **像素/FACT**：`$P/pixel_structure_20261108/{analysis,delivery}.json`、`$P/fact/{fact,inference}.json` 均存在。`$R/RESEARCH.md`（`275518012d78`）和本地 `L/RESEARCH.md`（`283b844e4c7a`）**不是同版**；远端导航 README 可用于找文件，不能代替后期本地汇总或覆盖勘误。
- **第 1 段定稿的机器可读证据**：`$H/stage1/` 与本地 `LH/stage1/` 的 `results.json`（`18194edd6ef5`）、`gate.json`（`8d9bb230206f`）、`repair_complete_grid.json`（`39b4fec8867f`）、`repair_checkpoint.json`（`ebfc11001c07`）、`guard_check.json`（`69fdfa8432df`）、`estimator_checks.json`（`479ee40addbe`）均哈希相同。核对阶段结论先读 #27–28，不要拿 `probe_report.md` 或 `superseded_20261124/` 当作最终门控。
