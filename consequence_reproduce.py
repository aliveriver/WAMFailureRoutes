"""Same-environment D_195 migration reproduction; CPU uses no occupied GPU."""
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from consequence_storage import ROOT, SOURCES, dump, sha
from metrics import auc
from model import Config, Scorer
from score import RGBQueries


@torch.inference_mode()
def run(store):
    state = torch.load(store / "scores/D_195/model.pt", map_location="cpu", weights_only=False)
    rows = json.loads((store / "manifest.json").read_text())["queries"]
    indices = [i for i, r in enumerate(rows) if r["split"] == "eval"]
    dataset = RGBQueries(store / "rgb_195", rows, indices, "predicted")
    model = Scorer("D", Config(**state["config"]))
    model.load_state_dict(state["model"])
    model.eval()
    scores = []
    for b in DataLoader(dataset, batch_size=16, num_workers=0):
        with torch.autocast("cpu", dtype=torch.bfloat16):
            value = model(b["current"], b["proprio"], b["language"], b["actions"], b["future"])
        scores.append(value.float().sigmoid().numpy())
    return np.concatenate(scores), np.asarray([rows[i]["failure"] for i in indices])


def main():
    torch.set_num_threads(4)
    start = time.monotonic()
    source, target = SOURCES[0]
    results = [run(p) for p in (source, target, source)]
    reference, labels = results[0]
    for scores, y in results[1:]:
        if not np.array_equal(labels, y) or not np.array_equal(reference, scores):
            raise RuntimeError("Same-environment migration or repeat predictions differ")
    stored = np.load(source / "scores/D_195/eval_scores.npy")
    for name, (scores, _) in zip(("before", "after", "repeat_before"), results):
        np.save(ROOT / f"migration_D195_{name}.npy", scores)
    report = {
        "status": "passed", "scorer": "existing_D_195", "device": "cpu",
        "precision": "autocast_bfloat16_float32_sigmoid", "batch": 16,
        "query_order": "original_manifest_eval_indices_ascending",
        "queries": len(reference), "weights_sha256": sha(source / "scores/D_195/model.pt"),
        "before_auroc": auc(labels, reference), "after_auroc": auc(labels, results[1][0]),
        "before_after_max_abs": float(np.max(np.abs(reference - results[1][0]))),
        "before_repeat_max_abs": float(np.max(np.abs(reference - results[2][0]))),
        "historical_gpu_comparison": {
            "max_abs": float(np.max(np.abs(reference - stored))),
            "auroc": auc(labels, stored),
            "scope": "CPU_and_CUDA_bfloat16_kernels_differ_not_a_migration_baseline",
        },
        "storage_copy_predictions_bitwise_equal": sha(source / "scores/D_195/eval_scores.npy") == sha(target / "scores/D_195/eval_scores.npy"),
        "seconds": time.monotonic() - start,
    }
    dump("migration_reproduction.json", report)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
