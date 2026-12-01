"""Find how the delivered diversity audit defines its within-state distance.

Section 2.1 quotes 'median about 0.33%' for the within-state normalised RMS.  My
own recomputation gives 0.80%.  Before calling that a discrepancy, check whether
the two numbers use the same denominator -- a different normalisation would explain
the factor without anything being wrong.

Prints the summary's distance-related fields and the formula from analyze.py.
"""
import json
import re
from pathlib import Path

D = Path("/home/Data3/duankaidi/WAMFailureRoutes/实验导航/00_总入口/08_LIBERO-Spatial当前数据/"
         "revision_20261118/proposal_diversity_cpu/20261120T102100Z")


def walk(node, prefix=""):
    if isinstance(node, dict):
        for key, value in node.items():
            walk(value, f"{prefix}/{key}")
    elif isinstance(node, list):
        if node and isinstance(node[0], (int, float)):
            return
    else:
        text = f"{prefix} = {node}"
        if any(token in prefix.lower() for token in
               ("dist", "rms", "norm", "median", "share", "pct", "d_s", "ds")):
            print(text)


def main():
    summary = json.loads((D / "summary.json").read_text())
    print("=== distance-related fields in summary.json ===")
    walk(summary)

    print("\n=== distance formulas referenced in analyze.py ===")
    source = (D / "analyze.py").read_text()
    for line_no, line in enumerate(source.splitlines(), 1):
        if re.search(r"(rms|norm|dist|D_s|sqrt|mean\()", line, re.I):
            text = line.strip()
            if text and not text.startswith("#"):
                print(f"  {line_no:4d}: {text[:120]}")


if __name__ == "__main__":
    main()
