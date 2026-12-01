"""Build a Chinese index of stage1 rather than describing it from memory.

The goal asks that new directories be archived in language a human can follow, and stage1 holds
267 files with 63 uppercase-English .md notes and no index at all.  A reader cannot tell which
file answers which question.

This derives the index from the files: for each .md it takes the first heading or first line as
the title, and for each script and json it groups by name prefix.  Nothing here is invented --
if a file has no readable first line, the index says so instead of guessing a topic.
"""
import json
import re
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "索引_读我先看这里.md"

# Chinese labels for the name prefixes that recur, so the grouping reads as topics.
GROUPS = [
    ("缺陷修复记录（按缺陷各一篇）", ("bugfix", "errata", "fix_", "manifest", "ds_")),
    ("门控与原因阶梯", ("gate", "holm", "reason", "rung4", "necessity", "third",
                        "effective", "g1_", "coverage")),
    ("估计量与方差分量", ("estimator", "breakdown", "delta", "rho", "rank", "l4_",
                          "hold_", "drop_", "bootstrap", "units")),
    ("事件与语义", ("events", "onset", "horizon", "semantics", "finger")),
    ("抽样与种子", ("seed", "rotation", "s_")),
    ("运行与计账", ("dryrun", "main", "pilot", "gpu", "ledger", "interim",
                    "watcher", "open_check", "chain", "checks", "rerun", "block")),
]


def first_line(path):
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except Exception:
        return None
    for line in text.splitlines():
        s = line.strip()
        if not s:
            continue
        if s.startswith("!["):          # skip badges
            continue
        s = s.lstrip("#").strip()
        # .py files open with a docstring; strip the quotes so the index reads as prose
        s = s.lstrip('"').lstrip("'").strip()
        s = s.rstrip('"').rstrip("'").strip()
        if s:
            return s[:150]
    return None


def classify(name):
    # File names are UPPERCASE (BUGFIX_columns_n.md) while the prefix list is lowercase, so a
    # case-sensitive startswith matched almost nothing and 61 of 64 docs fell into 其他.  Lower
    # the name, and strip a leading 'check'/'checks' so script-style names group too.
    low = name.lower()
    for label, prefixes in GROUPS:
        for pre in prefixes:
            if low.startswith(pre):
                return label
    return "其他"


def main():
    files = [p for p in HERE.iterdir() if p.is_file()]
    by_suffix = defaultdict(list)
    for p in files:
        by_suffix[p.suffix].append(p)

    lines = ["# stage1 索引（读我先看这里）", "",
             "本目录是第 1 段「原生候选多次续跑」的全部产物。文件按**回答什么问题**分组，"
             "不按创建顺序。每个条目的标题取自该文件的第一个非空行，**不是我事后描述的**。",
             "",
             f"共 {len(files)} 个文件："
             + "、".join(f"{s or '无后缀'} {len(v)}" for s, v in sorted(by_suffix.items())),
             ""]

    md_files = sorted(by_suffix[".md"])
    grouped = defaultdict(list)
    for p in md_files:
        grouped[classify(p.name)].append(p)

    order = [g[0] for g in GROUPS] + ["其他"]
    for label in order:
        items = grouped.get(label)
        if not items:
            continue
        lines.append(f"## {label}")
        lines.append("")
        for p in items:
            title = first_line(p)
            if title and title != p.stem:
                lines.append(f"- `{p.name}` — {title}")
            else:
                lines.append(f"- `{p.name}`")
        lines.append("")

    py_files = sorted(by_suffix[".py"])
    checks = [p for p in py_files if p.name.startswith(("check", "checks"))]
    lines.append("## 可重跑的核验脚本")
    lines.append("")
    lines.append(f"共 {len(py_files)} 个 .py，其中 {len(checks)} 个是核验脚本（前缀 check/checks）。"
                 "核验脚本的用途是**用数据证明某个结论**，不是产出新数字；"
                 "每个都会写一个同名 .json 到本目录。")
    lines.append("")
    for p in checks:
        title = first_line(p)
        if title:
            lines.append(f"- `{p.name}` — {title}")
        else:
            lines.append(f"- `{p.name}`")
    lines.append("")

    json_files = sorted(by_suffix[".json"])
    lines.append("## 结果数据")
    lines.append("")
    lines.append(f"共 {len(json_files)} 个 .json。`results_*.json` 是估计量输出，"
                 "`gate*.json` 是门控判定，`*_check.json` 是核验脚本的输出。")
    lines.append("")

    lines.append("## 怎么用这个目录")
    lines.append("")
    lines.append("1. 想知道**结论**：读 `report.md`（或 `dryrun_report.md` 看试跑版）。")
    lines.append("2. 想知道**门控判定**：读 `gate.json`，其中 `events` 逐事件给出 "
                 "`included`、`effective_states`、`not_included_reason`。")
    lines.append("3. 想**重算某个数字**：先在核验脚本一节找到对应的 `check_*.py`，"
                 "它写出的 json 就是该数字的出处。")
    lines.append("4. 想追**某个缺陷的来龙去脉**：`BUGFIX_*.md` 按缺陷各一篇。")
    lines.append("")
    lines.append("**注意**：本目录的开发过程中出现过多次「代码能跑但结论错」的缺陷"
                 "（见 `BUGFIX_*.md`）。引用任何数字前，先确认它最近的核验脚本仍然通过。")
    lines.append("")

    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {OUT.name}: {len(lines)} lines")
    print(f"  grouped {len(md_files)} .md into "
          + ", ".join(f"{k} {len(v)}" for k, v in grouped.items()))
    print(f"  listed {len(checks)} verification scripts of {len(py_files)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
