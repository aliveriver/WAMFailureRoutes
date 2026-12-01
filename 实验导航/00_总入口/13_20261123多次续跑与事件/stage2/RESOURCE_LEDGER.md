# Stage 2 资源账本

- B–E 累计 `18.5686/25` GPU 小时；协议 SHA256 `cdeec089288c5c151379b51e2043d50a34bff3b98add4550e5765c9ae0a28e02`。
- 项目占用 `182762479616` B；空闲 `9188610289664` B；最低预留 `32212254720` B。
- 已核对 CUDA/EGL 同属的物理 UUID：GPU-1015daa5-64f9-e6c0-7154-2d06eef53dd9, GPU-a55d433d-a09a-7d56-4234-78cbe810e553。
- GPU 共用汇总：2 次尝试、73 个单元、0.4294 GPU 小时；UUID：GPU-1015daa5-64f9-e6c0-7154-2d06eef53dd9。

| 阶段 | 新增/计划 | 阶段耗时（秒） | 已提交 HDF5 字节 | 状态 |
|---|---:|---:|---:|---|
| B | 24/24 | 550.50 | 163153054 | completed |
| C | 168/168 | 3388.37 | 1084901045 | completed |
| D | 1248/1248 | 25840.64 | 8083744723 | completed |
| E | 1920/1920 | 36881.84 | 10506215599 | completed |

逐次尝试（B–E 正式尝试已计入上表，不再相加；历史失败单独计入总上限）：

| 尝试 | 状态 | 提交单元 | 秒 | UUID | 共享 | 既有 PID | 显存前/后 MiB |
|---|---|---:|---:|---|---|---|---|
| B/B | completed | 24 | 550.50 | GPU-1015daa5-64f9-e6c0-7154-2d06eef53dd9 | False | [] | 1/5 |
| C/C | completed | 168 | 3388.37 | GPU-1015daa5-64f9-e6c0-7154-2d06eef53dd9 | False | [] | 1/5 |
| D/D_initial_blocked | blocked | 192 | 4097.14 | GPU-1015daa5-64f9-e6c0-7154-2d06eef53dd9 | False | [] | 1/5 |
| D/D_resume_2 | blocked | 0 | 52.15 | GPU-a55d433d-a09a-7d56-4234-78cbe810e553 | False | [] | 1/5 |
| D/D_resume_3 | all_cells_written | 1056 | 21691.36 | GPU-a55d433d-a09a-7d56-4234-78cbe810e553 | False | [] | 2/5 |
| E/E | blocked | 0 | 0.71 | GPU-a55d433d-a09a-7d56-4234-78cbe810e553 | 未核实 | [] | 1/1 |
| E/E_retry | blocked | 1213 | 22880.42 | GPU-a55d433d-a09a-7d56-4234-78cbe810e553 | False | [] | 1/235 |
| E/E_retry_2 | blocked | 26 | 564.72 | GPU-a55d433d-a09a-7d56-4234-78cbe810e553 | False | [] | 1/16130 |
| E/E_retry_3 | blocked | 0 | 23.23 | GPU-1015daa5-64f9-e6c0-7154-2d06eef53dd9 | False | [] | 2/378 |
| E/E_retry_4 | blocked | 45 | 924.14 | GPU-1015daa5-64f9-e6c0-7154-2d06eef53dd9 | True | [3907959] | 375/388 |
| E/E_retry_5 | blocked | 28 | 621.83 | GPU-1015daa5-64f9-e6c0-7154-2d06eef53dd9 | True | [3951259] | 384/226 |
| E/E_retry_6 | completed | 608 | 11866.79 | GPU-a55d433d-a09a-7d56-4234-78cbe810e553 | False | [] | 1/5 |
| B/B | blocked | 0 | 1.41 | GPU-1015daa5-64f9-e6c0-7154-2d06eef53dd9 | 未核实 | [] | 1/5 |
| C/C | blocked | 0 | 30.80 | GPU-1015daa5-64f9-e6c0-7154-2d06eef53dd9 | False | [] | 1/5 |
| C/C | blocked | 0 | 33.26 | GPU-1015daa5-64f9-e6c0-7154-2d06eef53dd9 | False | [] | 1/5 |

另计早期废弃草案的保守额度 `120` 秒，不是实测时长。
逐次开始/结束时刻、完整物理映射和错误见 JSON；原始 `nvidia-smi`、compute processes、pmon 和扫描证据见各检查点/预检文件。
中断不等于此前成功提交的单元作废；续跑按冻结三元组差集补齐，从未通过增发单元补数。
