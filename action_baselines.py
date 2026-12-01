"""CPU-only action baselines fitted on successful train windows."""
import json
from collections import defaultdict

import h5py
import numpy as np
import torch

from common import STORE, dump, sha


def main():
    manifest = json.loads((STORE / "manifest.json").read_text())
    checkpoint = STORE / "generator_195/comparison_2000.pt"
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    stats = saved["stats"]
    del saved
    train = [r for r in manifest["windows"] if r["split"] == "train" and not r["failure"]]
    sums = np.zeros((16, 7), np.float64)
    for r in train:
        with h5py.File(r["path"], "r") as h:
            sums += h["actions"][r["t"]:r["future_t"]]
    mean = sums / len(train)
    rows = []
    for r in manifest["windows"]:
        if r["split"] != "eval" or r["failure"]:
            continue
        with h5py.File(r["path"], "r") as h:
            actions = h["actions"][r["t"]:r["future_t"]]
            previous = h["actions"][r["t"] - 1] if r["t"] > 0 else None
        error = lambda baseline: float(np.mean(((actions - baseline) / stats["action_std"]) ** 2))
        rows.append({"task": r["task"], "source": r["source_demo_id"], "t": r["t"],
                     "success_train_mean_mse": error(mean), "physical_zero_mse": error(0.),
                     "all_train_normalization_mean_mse": error(stats["action_mean"]),
                     "repeat_previous_action_mse": error(previous) if previous is not None else None})
    def summarize(group):
        result = {"successful_eval_windows": len(group)}
        for key in ["success_train_mean_mse", "physical_zero_mse", "all_train_normalization_mean_mse", "repeat_previous_action_mse"]:
            values = [r[key] for r in group if r[key] is not None]
            result[key] = {"mean": float(np.mean(values)), "windows": len(values)}
        return result
    tasks = defaultdict(list)
    for r in rows:
        tasks[r["task"]].append(r)
    result = {"manifest_sha256": sha(STORE / "manifest.json"), "successful_train_windows": len(train),
              "mean_physical_action_by_horizon_step": mean.tolist(), "overall": summarize(rows),
              "tasks": {k: summarize(v) for k, v in tasks.items()},
              "normalization": "same fixed per-dimension action std as the generator",
              "hold_definition": "repeat actions[t-1] for all 16 steps; t=0 excluded from this baseline only",
              "zero_definition": "physical zeros, not zero in normalized coordinates",
              "comparison_note": "model aggregate MSE uses all successful eval windows; hold-action baseline has a separate denominator"}
    dump(STORE / "action_baselines.json", result)
    print(json.dumps(result["overall"]))


if __name__ == "__main__":
    main()
