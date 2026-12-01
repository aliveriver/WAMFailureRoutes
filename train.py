"""Train pixel WAM with success-only BC and all-outcome RGB supervision."""
import argparse
from collections import Counter
from dataclasses import asdict
import json
import os
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

from common import STORE, dump, log, sha, version
from data import Windows, train_statistics
from model import Config, PixelWAM, generation_loss


def state_to_device(batch, device):
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def atomic_save(path, state):
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def sampler_weights(rows):
    trajectories = Counter(r["path"] for r in rows)
    source_episodes = {}
    for r in rows:
        source_episodes.setdefault((r["task"], r["source_demo_id"]), set()).add(r["path"])
    return [1 / (trajectories[r["path"]] * len(source_episodes[(r["task"], r["source_demo_id"])]))
            for r in rows]


@torch.inference_mode()
def evaluate(model, rows, stats, device, batch_size=8, limit=None):
    dataset = Windows(rows if limit is None else rows[:limit], model.cfg.size, stats)
    loader = DataLoader(dataset, batch_size=batch_size, num_workers=2, pin_memory=True)
    model.eval()
    totals = Counter()
    per_task = {}
    for raw in loader:
        b = state_to_device(raw, device)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            action, pred = model(b["current"], b["proprio"], b["language"], b["actions"])
        pred = pred.float()
        error = (pred - b["future"]).abs()
        copy = (b["current"] - b["future"]).abs()
        change = copy.mean(2, keepdim=True) > .05
        mse = (pred - b["future"]).square()
        for k, idx in enumerate(raw["index"].tolist()):
            r = dataset.rows[idx]
            t = per_task.setdefault(r["task"], Counter())
            mask = change[k].expand_as(error[k])
            values = {
                "n": 1, "rgb_l1_sum": error[k].mean().item(),
                "copy_l1_sum": copy[k].mean().item(), "mse_sum": mse[k].mean().item(),
                "copy_mse_sum": copy[k].square().mean().item(),
                "change_error_sum": error[k][mask].sum().item(),
                "change_copy_sum": copy[k][mask].sum().item(),
                "change_elements": mask.sum().item(),
                "action_mse_sum": ((action[k].float() - b["actions"][k]).square().mean().item()
                                   if r["failure"] == 0 else 0),
                "mean_action_mse_sum": (b["actions"][k].square().mean().item()
                                        if r["failure"] == 0 else 0),
                "success_n": 1 - r["failure"],
                "gripper_correct": (int((action[k, :, 6] > 0).eq(b["actions"][k, :, 6] > 0).sum().item())
                                    if r["failure"] == 0 else 0),
            }
            # Gripper threshold in normalized coordinates corresponds to train mean;
            # report the true physical zero threshold separately below.
            if not r["failure"]:
                mean = float(stats["action_mean"][6])
                std = float(stats["action_std"][6])
                pa = action[k, :, 6].float() * std + mean
                ta = b["actions"][k, :, 6] * std + mean
                values["gripper_physical_sign_correct"] = int((pa > 0).eq(ta > 0).sum().item())
            totals.update(values)
            t.update(values)
    model.train()

    def finalize(t):
        n = t["n"]
        return {
            "windows": n, "rgb_l1": t["rgb_l1_sum"] / n, "copy_l1": t["copy_l1_sum"] / n,
            "psnr": -10 * np.log10(max(t["mse_sum"] / n, 1e-12)),
            "copy_psnr": -10 * np.log10(max(t["copy_mse_sum"] / n, 1e-12)),
            "change_l1": t["change_error_sum"] / max(t["change_elements"], 1),
            "copy_change_l1": t["change_copy_sum"] / max(t["change_elements"], 1),
            "success_action_mse": t["action_mse_sum"] / max(t["success_n"], 1),
            "train_mean_action_mse": t["mean_action_mse_sum"] / max(t["success_n"], 1),
            "gripper_physical_sign_accuracy": t["gripper_physical_sign_correct"] / max(t["success_n"] * 16, 1),
            "success_windows": t["success_n"], "change_elements": t["change_elements"],
        }
    return {"overall": finalize(totals), "tasks": {k: finalize(v) for k, v in per_task.items()},
            "change_threshold": .05, "change_threshold_rule": "fixed a priori RGB absolute difference > 0.05 averaged over RGB",
            "psnr_aggregation": "PSNR from mean window MSE; not mean of per-image PSNR"}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--seed", type=int, default=195)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--effective-batch", type=int, default=16)
    p.add_argument("--overfit", type=int, default=0)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--width", type=int, default=256)
    p.add_argument("--eval-final", action="store_true")
    p.add_argument("--future-mode", default="historical")
    p.add_argument("--run-dir", type=Path)
    p.add_argument("--training-cache", type=Path)
    args = p.parse_args()
    if not os.environ.get("CUDA_VISIBLE_DEVICES"):
        raise RuntimeError("Explicit single-GPU binding required")
    if args.effective_batch % args.batch:
        raise ValueError("Microbatch must divide effective batch")
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    seed_all(args.seed)
    device = torch.device("cuda:0")
    manifest = json.loads((STORE / "manifest.json").read_text())
    rows = [r for r in manifest["windows"] if r["split"] == "train"]
    stats = train_statistics(rows)
    if args.overfit:
        # Deterministically span tasks and successful/failed outcomes.
        rng = np.random.default_rng(args.seed)
        ids = rng.choice(len(rows), min(args.overfit, len(rows)), replace=False)
        rows = [rows[i] for i in sorted(ids)]
    cfg = Config(width=args.width, future_mode=args.future_mode)
    model = PixelWAM(cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=.01)
    name = ("overfit" if args.overfit else "generator") + f"_{args.seed}"
    out = args.run_dir or STORE / name
    name = out.name
    out.mkdir(parents=True, exist_ok=True)
    checkpoint = out / "latest.pt"
    if checkpoint.exists() and not args.resume:
        raise RuntimeError("Existing checkpoint requires explicit --resume")
    generator = torch.Generator().manual_seed(args.seed)
    start = 0
    if args.resume:
        saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if saved["manifest_sha256"] != sha(STORE / "manifest.json") or asdict(Config(**saved["config"])) != asdict(cfg):
            raise RuntimeError("Resume data/config mismatch")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        start = saved["step"]
        torch.set_rng_state(saved["torch_rng"])
        torch.cuda.set_rng_state_all(saved["cuda_rng"])
        np.random.set_state(saved["numpy_rng"])
        random.setstate(saved["random_rng"])
        # Epoch sampler state is recorded; the sampler is indexed by update below.
    if args.training_cache:
        from training_cache import CachedWindows
        assert cfg.size == 224 and not args.overfit
        dataset = CachedWindows(args.training_cache, rows, stats)
    else:
        dataset = Windows(rows, cfg.size, stats)
    accumulation = args.effective_batch // args.batch
    weights = torch.as_tensor(sampler_weights(rows), dtype=torch.double)
    # A step-indexed precomputed index stream gives exact data continuation at checkpoints.
    index_stream = torch.multinomial(weights, args.steps * args.effective_batch, replacement=True, generator=generator)
    index_stream = index_stream[start * args.effective_batch:].tolist()
    loader = DataLoader(dataset, batch_size=args.batch, sampler=index_stream,
                        num_workers=2, pin_memory=True, persistent_workers=True)
    iterator = iter(loader)
    identity = version()
    parameters = sum(p.numel() for p in model.parameters())
    log("training_start", name=name, config=asdict(cfg), parameters=parameters,
        windows=len(rows), manifest_sha256=sha(STORE / "manifest.json"),
        code=identity, seed=args.seed, planned_steps=args.steps, resume_step=start,
        gpu=str(torch.cuda.get_device_properties(0)), cuda_visible_devices=os.environ["CUDA_VISIBLE_DEVICES"],
        training_cache_sha256=sha(args.training_cache / "cache.json") if args.training_cache else None)
    # Baseline and fixed train learning-check samples do not select hyperparameters.
    monitor = [rows[i] for i in np.linspace(0, len(rows) - 1, min(96, len(rows))).astype(int)]
    if start == 0:
        baseline = evaluate(model, monitor, stats, device, args.batch)
        dump(out / "initial.json", baseline)
    torch.cuda.reset_peak_memory_stats()
    begun = time.monotonic()
    history = []
    model.train()
    for step in range(start, args.steps):
        optimizer.zero_grad(set_to_none=True)
        lr = 1e-4 * min(1., (step + 1) / (10 if args.overfit else 100))
        for group in optimizer.param_groups:
            group["lr"] = lr
        loss_totals = Counter()
        for _ in range(accumulation):
            b = state_to_device(next(iterator), device)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                a, rgb = model(b["current"], b["proprio"], b["language"], b["actions"])
                loss, detail = generation_loss(a, rgb, b["actions"], b["future"], b["success"])
            (loss / accumulation).backward()
            loss_totals.update({k: float(v.detach()) / accumulation for k, v in detail.items()})
            if hasattr(model, "future_diagnostics"):
                loss_totals.update({k: float(v) / accumulation for k, v in model.future_diagnostics.items()})
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
        if not torch.isfinite(grad_norm):
            raise RuntimeError("Nonfinite gradient")
        optimizer.step()
        if (step + 1) % 25 == 0 or step == start:
            record = {"step": step + 1, **loss_totals, "lr": lr,
                      "elapsed_seconds": time.monotonic() - begun,
                      "peak_allocated": torch.cuda.max_memory_allocated(),
                      "peak_reserved": torch.cuda.max_memory_reserved()}
            history.append(record)
            with (out / "learning.jsonl").open("a") as f:
                f.write(json.dumps(record) + "\n")
            log("training_update", name=name, **record)
        if (step + 1) % 250 == 0 or step + 1 == args.steps:
            state = {
                "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                "step": step + 1, "config": asdict(cfg), "stats": stats,
                "manifest_sha256": sha(STORE / "manifest.json"), "code": identity,
                "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state_all(),
                "numpy_rng": np.random.get_state(), "random_rng": random.getstate(),
            }
            atomic_save(checkpoint, state)
        if step + 1 in (2000, 4000, 6000, args.steps):
            measured = evaluate(model, monitor, stats, device, args.batch)
            dump(out / f"train_monitor_{step+1}.json", measured)
            log("training_monitor", name=name, step=step + 1, **measured["overall"])
    # No checkpoint selection on eval; final scheduled state is the report state.
    result = {
        "status": "complete", "steps": args.steps, "seed": args.seed,
        "parameters": parameters, "seconds": time.monotonic() - begun,
        "peak_allocated": torch.cuda.max_memory_allocated(),
        "peak_reserved": torch.cuda.max_memory_reserved(), "code": identity,
        "manifest_sha256": sha(STORE / "manifest.json"), "checkpoint_sha256": sha(checkpoint),
        "config": asdict(cfg), "micro_batch": args.batch, "effective_batch": args.effective_batch,
        "training_windows": len(rows),
        "training_cache_sha256": sha(args.training_cache / "cache.json") if args.training_cache else None,
    }
    if args.eval_final:
        evaluation_rows = [r for r in manifest["windows"] if r["split"] == "eval"]
        result["eval"] = evaluate(model, evaluation_rows, stats, device, args.batch)
    dump(out / "result.json", result)
    log("training_complete", name=name, steps=args.steps, seconds=result["seconds"])


if __name__ == "__main__":
    main()
