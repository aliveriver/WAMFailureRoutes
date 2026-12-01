"""Plot all verified collection curves without selecting sources or severity levels."""
import hashlib
import json
import os
from pathlib import Path

root = Path.cwd()
os.environ["MPLCONFIGDIR"] = str(root / "outputs/diagnosis_revision/mplconfig")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

source = root / "outputs/diagnosis_revision/collection_final.json"
report = json.loads(source.read_text())
assert report["episodes"] == 1767 and report["eligible_failure_pairs"] == 952
families = (
    "insufficient_grip", "premature_release", "carry_slip",
    "contact_oscillation", "wrist_tilt", "approach_overshoot",
)
colors = ("#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#222222")
markers = ("o", "s", "^", "D", "v", "X")
labels = {
    "put_the_bowl_on_the_plate": "Bowl / plate",
    "put_the_bowl_on_the_stove": "Bowl / stove",
    "put_the_bowl_on_top_of_the_cabinet": "Bowl / cabinet",
    "put_the_cream_cheese_in_the_bowl": "Cream cheese / bowl",
    "put_the_wine_bottle_on_the_rack": "Wine / rack",
    "put_the_wine_bottle_on_top_of_the_cabinet": "Wine / cabinet",
}
fig, axes = plt.subplots(2, 3, figsize=(14, 8), sharex=True, sharey=True)
nonmonotone = []
for axis, task in zip(axes.flat, report["tasks"]):
    for family, color, marker in zip(families, colors, markers):
        curve = task["curves"][family]
        cells = [curve["counts"][str(severity)] for severity in (.2, .4, .6, .8, 1.)]
        assert all(cell["denominator"] == task["qualified_sources"] for cell in cells)
        rates = [cell["failures"] / cell["denominator"] for cell in cells]
        axis.plot(
            (.2, .4, .6, .8, 1.), rates, color=color, marker=marker,
            linestyle="--" if family == "approach_overshoot" else "-",
            linewidth=1.5, markersize=5, alpha=.85, label=family.replace("_", " "),
        )
        if not curve["nondecreasing"]:
            nonmonotone.append((task["task"], family))
    axis.set_title(
        f'{labels[task["task"]]}   (n={task["qualified_sources"]}/10 sources)',
        fontsize=11, pad=9,
    )
    axis.set_xticks((.2, .4, .6, .8, 1.))
    axis.set_yticks((0, .25, .5, .75, 1.))
    axis.set_ylim(-.04, 1.04)
    axis.grid(axis="both", color="#DADADA", linewidth=.6)
    axis.set_axisbelow(True)
    axis.spines[["top", "right"]].set_visible(False)
for axis in axes[-1]:
    axis.set_xlabel("Severity")
for axis in axes[:, 0]:
    axis.set_ylabel("Observed failure rate")
assert len(nonmonotone) == 4
fig.suptitle("E6: all six tasks, six families and five fixed severity levels", fontsize=15, y=.98)
handles, legend_labels = axes.flat[0].get_legend_handles_labels()
fig.legend(handles, legend_labels, loc="lower center", bbox_to_anchor=(.5, .065),
           ncol=3, frameon=False, fontsize=10)
fig.text(
    .5, .025,
    "Each point uses all qualified sources in its panel. 57/60 sources; 952/1710 perturbed failures.\n"
    "32/36 observed curves are nondecreasing; four approach-overshoot curves are nonmonotone. "
    "No population monotonicity claim.",
    ha="center", va="center", fontsize=9, color="#444444",
)
fig.subplots_adjust(top=.91, bottom=.23, left=.065, right=.985, wspace=.13, hspace=.34)
target = root / "outputs/diagnosis_full/E6/failure_curves.png"
assert not target.exists(), "Refusing to overwrite figure"
fig.savefig(target, dpi=180, facecolor="white")
plt.close(fig)
metadata = {
    "input": str(source),
    "input_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
    "figure": str(target),
    "figure_sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
    "source_code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    "nonmonotone_curves": nonmonotone,
    "all_curves": 36,
    "all_severity_levels": [.2, .4, .6, .8, 1.],
}
target.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")
print(json.dumps(metadata, indent=2))
