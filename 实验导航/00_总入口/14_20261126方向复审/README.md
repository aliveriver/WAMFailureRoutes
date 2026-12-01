# 2026-11-26 换方向复审与目录入口

本目录是对 `prompts/review_new_direction_20261126.md` 的复审交付。原实验只读，目录整理另记。它汇总本地仓库、服务器
`/srv/wam/code/WAMFailureRoutes`、数据根 `/srv/wam/data/WAMFailureRoutes`
以及仿真仓库 `/srv/wam/user/LIBERO-plus` 中已经存在的报告、协议、清单和小型元数据。

## 阅读顺序

1. [总复审](review_new_direction_20261126.md)：逐项回答方向稿的 7 个问题、文献重叠、可行性和下一步门槛。
2. [实验总账](experiment_history.md)：按时间列出已运行、已更正、只做 CPU 前置检查、未执行的实验和猜测。
3. [事件定价复核](event_pricing.md)：只读重核 70 状态 × 4 候选 × 8 列的 2240 条既有续跑。
4. [LIBERO-Plus 工程复核](libero_plus_feasibility.md)：说明变体文件、初态形状、wrapper 和恢复链的兼容边界。
5. [证据位置对照](evidence_index.md)：历史报告的仓库相对路径与 SSH 真实入口；服务器不是本地 `outputs/` 的完整镜像。
6. [目录清单](directory_inventory.md)：[本地归档与回滚](local_organization.md)、[服务器新增入口及回退](remote_organization.md)、[资源盘点快照](resource_census.json)。
7. [交付文件校验清单](SHA256SUMS.txt)：只包括本轮报告、机器记录与复算脚本（不包含清单自己；不包含远端原有证据或导航备份）。

## 处置声明

- 本轮没有启动 GPU、仿真、正式 test 或数据采集。
- 本任务没有修改、覆盖或重命名既有 `headroom_event_chain_20261123/stage1/` 产物。盘点期间另有工作树变动；不回滚、不将它计为本次结果。
- 原始 HDF5、raw、模型权重、缓存、正式 test 锁和仿真虚拟环境均保持原位。
- 所谓“整理”采用原有项目的安全格式：小型报告和导航归入主题目录；有运行路径、哈希或 provenance 绑定的代码和数据不物理搬动。
- 本地实际移动 29 个文件，5 个兼容入口保留为同一文件的硬链接，1 个仍被脚本读取的输入原位不动。服务器新增两轮中文导航、复审镜像和代码仓阅读入口，实际移动历史数据目录 **0**。

复算入口：在本地项目根用 `.\.venv\Scripts\python.exe -B scripts/review_event_pricing_20261126.py --self-test` 做已知答案检查；去掉 `--self-test` 才会以 SSH 只读核对已冻结的开发网格并重写本次的 `event_pricing.json`。包内 [复算脚本副本](reproduce/review_event_pricing_20261126.py) 与该本地入口同字节；副本用于存档，不要在镜像的子目录直接运行默认模式。SSH 读者找旧证据请用本包的对照表，不把总账中的本地相对链接直接拼接到数据根。

