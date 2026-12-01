"""Observational audit; execute from repository via run_model.sh after full E4."""
import hashlib
import json
from pathlib import Path
import sys

import h5py
import numpy as np

root = Path.cwd()
sys.path.insert(0, str(root / "scripts"))
from metrics import bootstrap

out = root / "outputs/diagnosis_full"
report_path = out / "E4/results.json"
report = json.loads(report_path.read_text())
assert report["status"] == "valid" and report["complete_accounting"]
statistics_path = root / "models/libero/statistics.json"
statistics = json.loads(statistics_path.read_text())
low = np.asarray(statistics["actions_min"])
high = np.asarray(statistics["actions_max"])
ratios = {}
for row in report["pairs"]:
    ratios.setdefault(row["pair_key"], []).append(row)
records = []
for index in sorted((root / "data/multitask/full").glob("*/index.jsonl")):
    rows = [json.loads(line) for line in index.read_text().splitlines()]
    by_id = {row["case_id"]: row for row in rows}
    for row in rows:
        key = row["task"] + "__" + row["case_id"]
        if key not in ratios:
            continue
        seed_rows = ratios[key]
        assert {r["seed"] for r in seed_rows} == {195, 196, 197}
        partner = by_id[row["pair_id"]]
        start = row["intervention_t"]
        with h5py.File(index.parent / row["trajectory"]) as failed, h5py.File(
            index.parent / partner["trajectory"]
        ) as successful:
            fail = failed["actions"][start:start + 16].astype(float)
            success = successful["actions"][start:start + 16].astype(float)
        assert fail.shape == success.shape == (16, 7)
        clipped_fail = np.clip(fail, low, high)
        clipped_success = np.clip(success, low, high)
        sim_delta = np.clip(fail, -1, 1) - np.clip(success, -1, 1)
        stat_delta = clipped_fail - clipped_success
        denominator = float(np.linalg.norm(sim_delta))
        maximum_clip = max(
            float(np.abs(clipped_fail - fail).max()),
            float(np.abs(clipped_success - success).max()),
        )
        values = [r["ratio"] for r in seed_rows]
        records.append({
            "pair_key": key, "task": row["task"],
            "source_demo_id": row["source_demo_id"], "family": row["family"],
            "severity": row["severity"], "split": row["split"],
            "entire_pair_unclipped_exact": maximum_clip == 0,
            "max_statistics_clip_raw_action": maximum_clip,
            "sim_command_delta_l2": denominator,
            "statistics_command_delta_l2": float(np.linalg.norm(stat_delta)),
            "command_delta_retention": float(np.linalg.norm(stat_delta)) / denominator
            if denominator else None,
            "ratio": float(np.mean(values)) if all(v is not None for v in values) else None,
            "seed_ratios": values,
        })
assert len(records) == len(ratios)
assert sum(r["ratio"] is not None for r in records) == report["sensitivity_ratio"]["denominator_pairs"]


def summarize(part):
    valid = [r for r in part if r["ratio"] is not None]
    retention = [r["command_delta_retention"] for r in part
                 if r["command_delta_retention"] is not None]
    return {
        "pairs": len(part), "valid_ratio_pairs": len(valid),
        "independent_sources": len({(r["task"], r["source_demo_id"]) for r in part}),
        "entire_pair_unclipped_pairs": sum(r["entire_pair_unclipped_exact"] for r in part),
        "mean_ratio": float(np.mean([r["ratio"] for r in valid])) if valid else None,
        "ratio_quantiles_0_25_50_75_100": np.quantile(
            [r["ratio"] for r in valid], [0, .25, .5, .75, 1]
        ).tolist() if valid else None,
        "source_bootstrap": bootstrap(
            valid, lambda sample: float(np.mean([r["ratio"] for r in sample]))
        ),
        "command_retention_quantiles_0_25_50_75_100": np.quantile(
            retention, [0, .25, .5, .75, 1]
        ).tolist() if retention else None,
    }


result = {
    "status": "posthoc_observational_audit",
    "changes_to_collection_or_inference": False,
    "purpose": "Distinguish statistics clipping from residual E4 sensitivity contraction",
    "unclipped_definition": "All raw action entries of both 16-step blocks are exactly within released statistics bounds",
    "retention_definition": "L2(stats-clipped failure minus success) / L2(sim [-1,1]-clipped failure minus success), in raw action command coordinates",
    "limitations": [
        "Family/task/source mix differs across clipping strata; observational, not causal attribution",
        "Exact-unclipped subgroup is declared without test-driven tolerance tuning",
        "Retains all primary E4 pairs and all three paired seeds",
        "Command delta retention is not a physical trajectory distance ratio",
    ],
    "input_sha256": {
        str(path): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in (report_path, statistics_path, root / "configs/diagnosis_full.json",
                     Path(__file__).resolve())
    },
    "all": summarize(records),
    "entirely_unclipped": summarize([r for r in records if r["entire_pair_unclipped_exact"]]),
    "any_statistics_clip": summarize([r for r in records if not r["entire_pair_unclipped_exact"]]),
    "by_family": {family: summarize([r for r in records if r["family"] == family])
                  for family in sorted({r["family"] for r in records})},
    "by_task": {task: summarize([r for r in records if r["task"] == task])
                for task in sorted({r["task"] for r in records})},
    "by_task_source": {
        task + "/" + source: summarize([
            r for r in records if (r["task"], r["source_demo_id"]) == (task, source)
        ])
        for task, source in sorted({(r["task"], r["source_demo_id"]) for r in records})
    },
    "pairs": records,
}
target = out / "E4/input_clipping_audit.json"
assert not target.exists(), "Refusing to overwrite an audit"
target.write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps({key: result[key] for key in (
    "status", "all", "entirely_unclipped", "any_statistics_clip", "by_family"
)}, indent=2))
