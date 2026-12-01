"""Render and verify the v2 delivery against the frozen-grid outputs."""
import argparse
from pathlib import Path

from compare_repair_snapshot import EVENTS, HERE, read, write


def delivery(directory):
    sources = {name: read(directory / name) for name in ("results.json", "gate.json", "repair_comparison.json",
                                                         "repair_complete_grid.json", "missing_cells.json")}
    sources["../RESOURCE_LEDGER.json"] = read(directory.parent / "RESOURCE_LEDGER.json")
    sources["../stage0/baseline.json"] = read(directory.parent / "stage0/baseline.json")
    result, gate = (sources[name] for name in ("results.json", "gate.json"))
    if not result["info"]["final"] or not gate["final"]:
        raise ValueError("v2 delivery requires the complete-grid results and gate")
    checks = {}

    def ref(filename, key, *, percent=False, places=None):
        value = sources[filename]
        for part in key.split("."):
            value = value[int(part)] if isinstance(value, list) else value[part]
        rendered = ("无法估计" if value is None else "是" if value is True else "否" if value is False else
                    f"{value:.3%}" if percent else f"{value:.{places}f}" if places is not None else str(value))
        checks[f"{filename}:{key}"] = {"value": value, "display": rendered}
        return f"{rendered}（`{filename}:{key}`）"

    g, r, m, grid, ledger, base, compare = ("gate.json", "results.json", "missing_cells.json",
        "repair_complete_grid.json", "../RESOURCE_LEDGER.json", "../stage0/baseline.json", "repair_comparison.json")
    lines = ["# 第 1 段补跑与重判 v2", "", "## 覆盖和补跑", "",
             f"试点采了早期列，主测量扩样时只采了后续列，留下 {ref(m, 'missing_cells')} 个缺格。"
             f"现有 {ref(grid, 'unique_cells')} 个完整单元，冻结计划 {ref(grid, 'expected_cells')} 个。", "",
             "| 层 | A 完整 / 期望 | B 完整 / 期望 |", "|---|---|---|"]
    for layer in "MFS":
        counts = [f"{ref(name, f'layers.{layer}.complete_states')} / {ref(name, f'layers.{layer}.expected_states')}"
                  for name in (m, grid)]
        lines.append(f"| {layer} | {counts[0]} | {counts[1]} |")
    lines += ["", f"新增 {ref(ledger, 'repair.new_runs')} 条，任务占卡 {ref(ledger, 'repair.gpu_hours', places=3)} 小时，"
              f"计入环境加载失败的累计占卡 {ref(ledger, 'repair.cumulative_gpu_hours', places=3)} 小时。"
              f"续跑目录增加 {ref(ledger, 'repair.directory_growth_bytes')} 字节，"
              f"成功补跑批次错误数 {ref(ledger, 'repair.errors')}。", "",
              "## 七问", "", "### 一、HeadroomBench 做过什么？", "",
              "原研究测量换续跑后的成功排序与可兑现空间。本项目在 LIBERO-Spatial 的原生候选上，"
              "额外测量接触、抬起、保持和滑落的候选差异有多大比例被重抽。见 `../stage0/literature_check.md`。", "",
              "### 二、换种子后还有多少选择空间？", "",
              f"全帧历史单列增益是 {ref(base, 'single_column_gain', percent=True)}，覆盖 {ref(base, 'n_states')} 个状态。"
              "新列分层估计如下。加权总体按冻结层权重估计，和历史全帧单列的采样、续跑口径有别。", "",
              "| 层 | 纳入 / 期望 | O¹ | O^L | R^L |", "|---|---|---|---|---|"]
    for layer in ("M", "F", "S", "overall"):
        prefix = f"{layer}.headroom"
        values = [ref(r, f"{prefix}.{key}", percent=True) for key in ("O1", "OL", "RL")]
        denominator = f"{ref(r, prefix + '.states_used')} / {ref(r, prefix + '.states_expected')}"
        lines.append(f"| {layer} | {denominator} | " + " | ".join(values) + " |")
    lines += ["", "原文原生候选的 R^L 上限见 `../stage0/literature_check.md` §4。", "",
              f"G1 {'通过' if gate['G1']['pass'] else '未通过'}（`gate.json:G1.pass`）。"
              f"点估计 {ref(g, 'G1.point', percent=True)}，区间 [{ref(g, 'G1.lo', percent=True)}，"
              f"{ref(g, 'G1.hi', percent=True)}]。最大两个贡献状态占 {ref(r, 'M.headroom_sensitivity.top2_share', percent=True)}。", "",
              "### 三、事件比成功更稳定吗？", "",
              f"M 层成功重抽比例为 {ref(g, 'rho_success_M', percent=True)}。"
              f"历史缺格的对照值为 {ref(compare, 'rows.M 成功 ρ.0', percent=True)}。",
              f"M 层 p̂_b 为 {ref(r, 'M.r0_breakdown_paired.p_b', percent=True)}，"
              f"纳入 {ref(r, 'M.r0_breakdown_paired.states_used')} 个完整 M 状态。原文比例及其候选条件见 "
              "`../stage0/literature_check.md` §3。本项目按首列成败混合抽取 M 层。模型预测网格见 "
              "`../stage0/baseline.json:prediction_grid` 和 `report.md` 的预测网格表。", "",
              "| 事件 | 配对状态 / M 期望 | 有效状态 | 基率 | ρ | Δρ | Δρ_w | 冻结原因 |",
              "|---|---|---|---|---|---|---|---|"]
    for event in EVENTS:
        item = gate["events"][event]
        prefix = f"events.{event}"
        denominator = ref(g, prefix + ".states_used") + " / " + ref(grid, "layers.M.expected_states")
        values = [ref(g, prefix + ".effective_states")] + [ref(g, prefix + "." + key, percent=True)
                  for key in ("base_rate", "rho", "delta_rho", "delta_rho_within") if key in item]
        values += ["无法估计"] * (5 - len(values))
        lines.append(f"| {event} | {denominator} | " + " | ".join(values)
                     + f" | {ref(g, prefix + '.reason.primary')} |")
    g2 = "通过" if gate["G2"]["pass"] else "已检验，未通过" if gate["G2"]["tested"] else "未检验，无法判断"
    lines.extend(["", f"G2 **{g2}**（`gate.json:G2.tested/pass`）。"
                  "如 `E_drop` 的重抽比例取到上界，该值表示合并候选方差被截断为零，需结合有效状态数解读。", "",
                  "### 四、事件更能选对动作吗？", "",
                  f"Spearman 和 Kendall 的事件减成功差值，按同一可计算状态配对，每个区间使用 "
                  f"{ref(r, 'M.paired_rank_intervals.n_boot')} 次来源聚类 bootstrap。", "",
                  "| 统计量 | 事件 | 纳入 / 期望 | 差值 | Holm 区间 |", "|---|---|---|---|---|"])
    for metric in ("spearman", "kendall"):
        for event in EVENTS:
            prefix = f"M.paired_rank_intervals.{metric}.{event}"
            item = result["M"]["paired_rank_intervals"][metric][event]
            interval = "无法估计"
            if "holm_interval" in item:
                interval = "[" + ref(r, prefix + ".holm_interval.lo", places=4) + "，" + ref(r, prefix + ".holm_interval.hi", places=4) + "]"
            lines.append(f"| {metric} | {event} | {ref(r, prefix + '.states_used')} / {ref(r, prefix + '.states_expected')}"
                         f" | {ref(r, prefix + '.point', places=4)} | {interval} |")
    lines.extend(["", "| 事件 | Δ_sel [95% 区间] | 可用空间 | 纳入 / M 期望 | 块内排序相关 [95% 区间] | 纳入 / M 期望 | 可评估 |",
                  "|---|---|---|---|---|---|---|"])
    for event in EVENTS:
        delta = [ref(r, f"M.delta_selection.{event}.{key}", percent=True) for key in ("delta_sel", "available_space")]
        sizes = [ref(r, f"M.{key}.{event}.states_used") + " / " + ref(grid, "layers.M.expected_states")
                 for key in ("delta_selection", "inblock_validity")]
        selection_ci = "，".join(ref(r, f"M.selection_intervals.{event}.{bound}", percent=True) for bound in ("lo", "hi"))
        inblock_ci = "，".join(ref(r, f"M.inblock_validity.{event}.interval.{bound}", places=4) for bound in ("lo", "hi"))
        lines.append(f"| {event} | {delta[0]} [{selection_ci}] | {delta[1]} | {sizes[0]} | "
                     f"{ref(r, f'M.inblock_validity.{event}.rho_rank', places=4)} [{inblock_ci}] | "
                     f"{sizes[1]} | {ref(r, f'M.inblock_validity.{event}.evaluable')} |")
    trigger = {True: "门控记录触发第二段，停在这里等待授权。", False: "按冻结门控停止原生事件路线。",
               None: "本段的完整测量已经交付，原 Goal 的后续触发条件尚未判定。"}[gate["stage2_trigger"]]
    lines.extend(["", "分桶的有效状态数和删桶敏感性见 `repair_comparison.md` 与 `results.json:M.buckets._sensitivity`。", "",
                  "### 五、执行前能预测事件吗？", "", "执行前预测和各选择器的比较尚未测量。", "",
                  "### 六、闭环成功率有变化吗？", "", "闭环成功率尚未测量。", "",
                  "### 七、停在哪一段？", "", trigger + "（`gate.json:stage2_trigger`）适用范围为冻结样本中的原生候选。"
                  "A/B 表保留了历史估计及覆盖。当前测量采用 B，历史快照作为覆盖变更对照。", "",
                  "**工程可靠性**　历史 1a 只覆盖部分候选，记录了前缀差异和输入缺失。"
                  "补跑每条轨迹与历史 r4 的块内前缀核对，并校验了新增文件的元数据、哈希及抽样种子。"
                  "见 `repair_checkpoint.json`、`repair_seed_check.json` 和 `estimator_checks.json`。"])
    return "\n".join(lines) + "\n", checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=HERE)
    parser.add_argument("--render", action="store_true")
    args = parser.parse_args()
    path = args.root / "交付_第1段结论_v2.md"
    expected, checks = delivery(args.root)
    if args.render:
        path.write_text(expected, encoding="utf-8")
    comparison = read(args.root / "repair_comparison.json")
    g1 = comparison["rows"]["G1 点估计、区间和通过"][1]
    markdown = (args.root / "repair_comparison.md").read_text(encoding="utf-8")
    valid = (path.read_text(encoding="utf-8") == expected and comparison["B_final"]
             and g1 == read(args.root / "gate.json")["G1"] and str(g1["point"]) in markdown)
    write(args.root / "numbers_check.json", {"final": True, "pass": valid, "references": checks})
    return 0 if valid else 1


if __name__ == "__main__":
    raise SystemExit(main())
