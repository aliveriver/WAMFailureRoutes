# 第 1 段 A/B 重判尚不可做

A 为历史快照（`final=false`），覆盖 M 8/30, F 4/8, S 8/32（`missing_cells.json:layers`）。B 需要完整冻结网格；截至本次交付，未启动补跑，B 不存在。

在同一份缺格数据上，独立探索目录复算结果见 `repair_evidence/exploration/`。G1 点估计及区间一致：True；M 层成功重抽率一致：True。整个输出不逐字节相同：覆盖标记、事件完整网格数、基率和未检验字段等已修正；详见 `repair_evidence/exploration/snapshot_comparison.json`。这些不是 B 的估计，不能用于触发后续段。
