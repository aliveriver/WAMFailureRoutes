"""Evaluate a scheduled pixel-structure checkpoint; no training choices here."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time

import numpy as np
import torch

from common import STORE, dump, sha, version
from model import Config, PixelWAM
from model import generation_loss
from data import Windows
from train import evaluate, state_to_device


def benchmark(model, manifest, stats, run):
    rows = [r for r in manifest["windows"] if r["split"] == "train"]
    # Both outcomes, selected by metadata order, for every architecture.
    chosen = [next(r for r in rows if r["failure"] == f) for f in (0, 1)] * 2
    data = Windows(chosen, model.cfg.size, stats)
    samples = [data[i] for i in range(4)]
    batch = {k: torch.stack([s[k] for s in samples]) for k in samples[0]}
    b = state_to_device(batch, torch.device("cuda:0"))
    model.train()
    elapsed = []
    torch.cuda.reset_peak_memory_stats()
    for iteration in range(22):
        torch.cuda.synchronize()
        start = time.perf_counter()
        model.zero_grad(set_to_none=True)
        for _ in range(4):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                action, rgb = model(b["current"], b["proprio"], b["language"], b["actions"])
                loss, _ = generation_loss(action, rgb, b["actions"], b["future"], b["success"])
            (loss / 4).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        torch.cuda.synchronize()
        if iteration >= 2:
            elapsed.append(time.perf_counter() - start)
    record = {"forward_backward_ms_per_effective16": 1000 * float(np.mean(elapsed)),
              "forward_backward_windows_per_second": 16 / float(np.mean(elapsed)),
              "peak_allocated": torch.cuda.max_memory_allocated(),
              "scope": "Common GPU-resident train batch, micro4 x accumulation4, forward/backward/clip; no optimizer update or checkpoint modification"}
    model.zero_grad(set_to_none=True)
    model.eval()
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for name, function in (("action", lambda: model.propose_action(b["current"][:1], b["proprio"][:1], b["language"][:1])),
                               ("future_rgb", lambda: model.predict_future(b["current"][:1], b["proprio"][:1], b["language"][:1], b["actions"][:1]))):
            for _ in range(3):
                function()
            torch.cuda.synchronize()
            start = time.perf_counter()
            for _ in range(20):
                function()
            torch.cuda.synchronize()
            record[name + "_ms_batch1"] = (time.perf_counter() - start) * 1000 / 20
    record["gpu"] = str(torch.cuda.get_device_properties(0))
    record["cuda_visible_devices"] = os.environ["CUDA_VISIBLE_DEVICES"]
    dump(run / "benchmark.json", record)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--benchmark-only", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(4)
    assert os.environ.get("CUDA_VISIBLE_DEVICES", "").isdigit()
    subprocess.run(["nvidia-smi"], check=True)
    checkpoint = args.run / "latest.pt"
    result = json.loads((args.run / "result.json").read_text())
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    assert saved["step"] == result["steps"] == 8000
    assert sha(checkpoint) == result["checkpoint_sha256"]
    assert saved["manifest_sha256"] == sha(STORE / "manifest.json")
    manifest = json.loads((STORE / "manifest.json").read_text())
    rows = [r for r in manifest["windows"] if r["split"] == "eval"]
    model = PixelWAM(Config(**saved["config"])).cuda()
    model.load_state_dict(saved["model"], strict=True)
    if args.benchmark_only:
        benchmark(model, manifest, saved["stats"], args.run)
        return
    metrics = evaluate(model, rows, saved["stats"], torch.device("cuda:0"), batch_size=4)
    dump(args.run / "evaluation.json", {"checkpoint_sha256": sha(checkpoint),
         "manifest_sha256": saved["manifest_sha256"], "generator_seed": result["seed"],
         "mode": model.cfg.future_mode, "evaluation_code": version(), "metrics": metrics,
         "test_content_opened": False})
    print(json.dumps(metrics["overall"]), flush=True)


if __name__ == "__main__":
    main()
