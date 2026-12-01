"""Scientific comparison of completed scorer seeds and source bootstrap intervals."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from common import STORE, dump, sha


def main():
    reports = [("e3.json", "2k WAM: patch projection"),
               ("e3_encoded.json", "2k WAM: full RGB encoder")]
    if (STORE / "e3_encoded_step8000.json").exists():
        reports.append(("e3_encoded_step8000.json", "8k WAM: full RGB encoder"))
    fig, axes = plt.subplots(1, len(reports), figsize=(5 * len(reports), 4.8), sharey=True)
    colors = ["#a4492e", "#167d8d", "#c39020", "#294b72"]
    markers = ["o", "s", "^"]
    provenance = {}
    for ax, (name, title) in zip(axes, reports):
        path = STORE / name
        if not path.exists():
            ax.set_title(title + " (pending)")
            continue
        report = json.loads(path.read_text())
        provenance[name] = sha(path)
        for j, (seed, row) in enumerate(sorted(report["scorer_seeds"].items())):
            for i, group in enumerate(["D", "H", "V", "R"]):
                result = row["groups"][group]
                x = i + (j - 1) * .13
                low, high = result["auroc_bootstrap"]["ci95"]
                ax.vlines(x, low, high, color=colors[i], alpha=.6, lw=1.4)
                ax.scatter(x, result["auroc"], color=colors[i], marker=markers[j], s=34, zorder=3)
        ax.set_title(title, fontsize=11)
        ax.set_xticks(range(4), ["D: action", "H: mixed", "V: predicted", "R: real"])
        ax.set_ylim(0, 1.03)
        ax.axhline(.5, color="#777777", lw=.8, ls="--")
        ax.grid(axis="y", alpha=.17)
        ax.spines[["top", "right"]].set_visible(False)
        ax.text(.02, .04, f"{len(report['scorer_seeds'])} completed seeds", transform=ax.transAxes, fontsize=9)
    axes[0].set_ylabel("Failure-positive eval AUROC")
    fig.suptitle("Frozen pixel WAM pathway comparisons | 17 independent eval sources", fontsize=12)
    fig.legend(handles=[Line2D([], [], marker=m, ls="", color="#333333", label=str(s))
                        for s, m in zip([195, 196, 197], markers)],
               loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(.5, .04))
    fig.text(.5, .01, "Intervals: 95% source-cluster bootstrap for each fixed model; R is trained on real RGB.",
             ha="center", fontsize=8)
    fig.tight_layout(rect=(0, .13, 1, .93))
    output = STORE / "scoring_comparison.png"
    fig.savefig(output, dpi=180)
    summary_path = STORE / "summary.json"
    summary = json.loads(summary_path.read_text())
    summary["scoring_figure"] = {"path": str(output), "sha256": sha(output), "input_sha256": provenance}
    dump(summary_path, summary)
    print(output)


if __name__ == "__main__":
    main()
