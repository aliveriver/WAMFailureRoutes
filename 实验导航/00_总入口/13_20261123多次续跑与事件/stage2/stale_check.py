"""Audit current delivery prose and explicitly labeled historical claims."""
from __future__ import annotations

import argparse
from pathlib import Path
import re

from common import read_json, sha, write_json
from finalize_stage2 import RESEARCH_TITLE


CLAIMS = re.compile(r"未启动|未运行|未执行|未开始|未完成|未测量|(?:完全)?未测|待补|尚未|未计算|一次都没执行|"
                    r"未获得(?:位移|成功|事件)|等待\s*GPU|GPU\s*阻塞|仅完成\s*240|缺口\s*600|"
                    r"缺少\s*1600|stage2_trigger=false|pending continuation", re.I)
CURRENT = ("stage2/report.md", "stage2/native_vs_offset.md", "stage2/repair_comparison.md", "stage2/交付_第2段结论.md",
           "stage2/POST_FREEZE_CHANGES.md", "stage2/索引_读我先看这里.md", "stage2/RESOURCE_LEDGER.md", "stage2/research_v2.md",
           "stage1/STATUS.md", "stage1/索引_读我先看这里.md", "stage1/POST_FREEZE_CHANGES.md",
           "索引_目录说明.md", "RESOURCE_LEDGER.md")


def scan(path, name, weighted, *, research=False):
    hits = []
    section = subsection = ""
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if line.startswith("## "):
            section, subsection = line, ""
        elif line.startswith("### "):
            subsection = line
        if research and not any(term in section for term in ("事件稳定性测量", "第 1 段", "第 2 段")):
            continue
        for match in CLAIMS.finditer(line):
            phrase = match[0]
            if ("历史" in section or "补跑前" in section
                    or "历史记录" in section or "上方只保留" in line):
                context = "historical_section"
            elif phrase == "stage2_trigger=false" and "原生自动门控" in line:
                context = "native_only"
            elif phrase == "未启动" and re.search(r"Stage 3/4|`stage3/`、`stage4/`", line):
                context = "outside_authorization"
            elif phrase == "未测量" and all(word in line for word in ("第 3 段", "第 4 段")) and "独立测量见" in line:
                context = "outside_authorization"
            elif phrase == "未计算" and "加权总体未计算" in line and not weighted:
                context = "extension_not_measured"
            else:
                context = "stale_or_unverified"
            hits.append({"file": name, "line": number, "phrase": phrase, "context": context,
                         "section": section, "subsection": subsection, "text": line})
    return hits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chain", type=Path, required=True)
    parser.add_argument("--research", type=Path)
    parser.add_argument("--out", type=Path, help="Write a separate audit for the host's RESEARCH.md")
    args = parser.parse_args()
    if args.out is not None and args.research is None:
        parser.error("--out requires --research")
    chain = args.chain.resolve()
    stage2 = chain / "stage2"
    weighted = read_json(stage2 / "results.json")["overall"]["measured"]
    hits = [hit for name in CURRENT for hit in scan(chain / name, name, weighted)]
    if args.research is not None:
        section = (stage2 / "research_v2.md").read_text(encoding="utf-8").strip()
        research_text = args.research.read_text(encoding="utf-8")
        if research_text.count(RESEARCH_TITLE) != 1 or section not in research_text:
            raise ValueError(f"missing, stale or duplicate current research section: {args.research}")
        hits.extend(scan(args.research, "RESEARCH.md", weighted, research=True))
    stale = [hit for hit in hits if hit["context"] == "stale_or_unverified"]
    if stale:
        raise ValueError(f"stale claims in current prose: {stale}")
    result = {"final": True, "pass": True, "files_scanned": list(CURRENT),
              "weighted_FS_measured": weighted, "stale_hits": [], "reviewed_mentions": hits}
    if args.research is None:
        write_json(stage2 / "stale_check.json", result)
    else:
        if args.out is not None:
            write_json(args.out, {"final": True, "pass": True, "research_sha256": sha(args.research),
                "shared_section_sha256": sha(stage2 / "research_v2.md"), "stale_hits": [],
                "reviewed_mentions": [hit for hit in hits if hit["file"] == "RESEARCH.md"]})
        print(f"Checked current section and {sum(hit['file'] == 'RESEARCH.md' for hit in hits)} contextual mentions: {args.research}")


if __name__ == "__main__":
    main()
