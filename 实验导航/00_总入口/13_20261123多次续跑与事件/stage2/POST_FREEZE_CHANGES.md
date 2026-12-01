# 冻结后实现修订与执行记录

- Stage 1：候选数参数化；完整 `(state, slot, r)` 去重及 fail-fast；同可分析子集用于网格、有效状态、基率和纳入；`E_hold` 按 `>0` 基率，Holm 零 p=`1/2001`，布尔交集及两种 permutation z 分开。`stage1_regression.json` 逐字节验证 K_c=4 的 results/gate/report。
- `offsets.py` 只修 κ 文档；冻结 `offsets_manifest.json` 的预测独立对照 B 实测。没有 κ 重标定或结果驱动协议改动。
- A 的 manifest/缺口、完整性护栏、独立 K_c=7 四项检查和分析脚本均与协议绑定。未修改定义、候选、阈值、种子、筛查或授权边界。
- `egl_uuid.py` 和运行入口核验二进制 EGL UUID/归一化 PCI 与 CUDA 同物理设备。B 的映射失败、C 的环境失败保留原始证据和时长。
- D/E 中断后由恢复入口按检查点与磁盘精确差集续跑；`resume_stage2_E.py` 自动扫描所有卡，显式绑定已核验设备；预检记录进程、显存与余量，发生变化时只停止本任务。
- E 的一次只读盘点在 GPU 启动前超时（证据见 `history_storage_preflight/`，GPU 用量为零）。续跑器只延长 `du` 等待，256 GiB 项目上限及 30 GiB 最低预留保持不变。
- `checkpoint_utils.py` / `finalize_stage2.py` / `numbers_check.py` / `stale_check.py` 和可移植哈希清单只处理计账、交付及证据核对，不改估计量或冻结输入。
