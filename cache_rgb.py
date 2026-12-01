"""Freeze a scheduled generator, decode RGB, and cache only explicit RGB pathways."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import re
import time

import numpy as np
from PIL import Image, ImageDraw
import torch
from torch.utils.data import DataLoader

from common import STORE, dump, log, sha
from data import Windows
from model import Config, PixelWAM
from train import state_to_device


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=195)
    p.add_argument("--tag", default="")
    p.add_argument("--required-step", type=int)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument("--shared-inputs", type=Path)
    args = p.parse_args()
    if args.tag and not re.fullmatch(r"[A-Za-z0-9_]+", args.tag):
        raise ValueError("Cache tag must contain only letters, digits and underscores")
    torch.set_num_threads(4)
    manifest = json.loads((STORE / "manifest.json").read_text())
    checkpoint = args.checkpoint or STORE / f"generator_{args.seed}/latest.pt"
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if args.required_step is not None and saved["step"] != args.required_step:
        raise RuntimeError("Scheduled checkpoint step differs from requested cache")
    if saved["manifest_sha256"] != sha(STORE / "manifest.json"):
        raise RuntimeError("Generator and manifest differ")
    cfg = Config(**saved["config"])
    model = PixelWAM(cfg).cuda().eval()
    model.load_state_dict(saved["model"])
    model.requires_grad_(False)
    rows, stats = manifest["queries"], saved["stats"]
    dataset = Windows(rows, cfg.size, stats)
    loader = DataLoader(dataset, batch_size=8, num_workers=2, pin_memory=True)
    n = len(rows)
    out = args.output or STORE / (f"rgb_{args.seed}" + ("_" + args.tag if args.tag else ""))
    out.mkdir(parents=True, exist_ok=True)
    if (out / "cache.json").exists():
        old = json.loads((out / "cache.json").read_text())
        if (old["checkpoint_sha256"] != sha(checkpoint)
                or old["manifest_sha256"] != sha(STORE / "manifest.json")):
            raise RuntimeError("Existing cache belongs to a different experiment")
        if any(sha(path) != expected for path, expected in old["files"].items()):
            raise RuntimeError("Existing cache integrity failure")
        log("RGB_cache_reused", cache=str(out))
        return
    arrays = {}
    for name in ("current", "predicted", "real"):
        path = out / (name + ".npy")
        if args.shared_inputs and name != "predicted":
            target = (args.shared_inputs / path.name).resolve(strict=True)
            if not path.exists():
                path.symlink_to(target)
            assert path.resolve() == target
            arrays[name] = np.load(path, mmap_mode="r")
            assert arrays[name].shape == (n, 2, 3, cfg.size, cfg.size)
        else:
            arrays[name] = np.lib.format.open_memmap(
                path, mode="w+", dtype=np.uint8, shape=(n, 2, 3, cfg.size, cfg.size))
    actions = np.empty((n, 16, 7), np.float32)
    proprio = np.empty((n, cfg.proprio_dim), np.float32)
    language = np.empty((n, cfg.language_dim), np.float32)
    torch.cuda.reset_peak_memory_stats()
    started, count = time.monotonic(), 0
    sensitivity_sum = 0.
    with torch.inference_mode():
        for raw in loader:
            b = state_to_device(raw, torch.device("cuda:0"))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred = model.predict_future(b["current"], b["proprio"], b["language"], b["actions"])
            ids = raw["index"].numpy()
            for key, value in (("current", b["current"]), ("predicted", pred), ("real", b["future"])):
                pixels = (value.float().cpu().numpy() * 255).round().clip(0, 255).astype(np.uint8)
                if args.shared_inputs and key != "predicted":
                    assert np.array_equal(arrays[key][ids], pixels), "Shared RGB alignment differs"
                else:
                    arrays[key][ids] = pixels
            actions[ids] = raw["actions"].numpy()
            proprio[ids] = raw["proprio"].numpy()
            language[ids] = raw["language"].numpy()
            # Fixed-action interface is exercised above; this separate perturbation
            # measures action sensitivity and does not change the cached candidates.
            if count == 0:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    other = model.predict_future(b["current"], b["proprio"], b["language"], -b["actions"])
                sensitivity_sum = float((pred.float() - other.float()).abs().mean())
            count += len(ids)
    torch.cuda.synchronize()
    seconds = time.monotonic() - started
    for a in arrays.values():
        a.flush()
    if args.shared_inputs:
        target = (args.shared_inputs / "conditions.npz").resolve(strict=True)
        with np.load(target) as old:
            assert all(np.array_equal(old[k], v) for k, v in
                       (("actions", actions), ("proprio", proprio), ("language", language)))
        if not (out / "conditions.npz").exists():
            (out / "conditions.npz").symlink_to(target)
        assert (out / "conditions.npz").resolve() == target
    else:
        np.savez_compressed(out / "conditions.npz", actions=actions, proprio=proprio, language=language)
    # Fixed hash-order one pair per available task, independent of model quality.
    selected = []
    for task in sorted({r["task"] for r in rows if r["split"] == "eval"}):
        pairs = {}
        for i, r in enumerate(rows):
            if r["task"] == task and r["split"] == "eval":
                for key in r["pair_keys"]:
                    pairs.setdefault(key, {})[r["failure"]] = i
        valid = [(key, indices) for key, indices in pairs.items() if set(indices) == {0, 1}]
        key, pair = min(valid, key=lambda item: __import__("hashlib").sha256(item[0].encode()).hexdigest())
        for label in (0, 1):
            selected.append(pair[label])
    canvas = Image.new("RGB", (6 * cfg.size, len(selected) * (cfg.size + 24)), "white")
    draw = ImageDraw.Draw(canvas)
    for y, idx in enumerate(selected):
        row = rows[idx]
        draw.text((4, y * (cfg.size + 24)), f"{row['task']} | failure={row['failure']} | t={row['t']}", fill="black")
        for j, key in enumerate(("current", "predicted", "real")):
            for camera in range(2):
                image = Image.fromarray(arrays[key][idx, camera].transpose(1, 2, 0))
                canvas.paste(image, ((j * 2 + camera) * cfg.size, y * (cfg.size + 24) + 24))
    canvas.save(out / "representatives.png")
    report = {
        "status": "complete", "generator_seed": args.seed, "generator_step": saved["step"],
        "checkpoint_sha256": sha(checkpoint), "manifest_sha256": sha(STORE / "manifest.json"),
        "files": {str(p): sha(p) for p in out.glob("*.npy")},
        "conditions_sha256": sha(out / "conditions.npz"),
        "queries": n, "prediction_seconds": seconds,
        "milliseconds_per_query": 1000 * seconds / n,
        "peak_allocated": torch.cuda.max_memory_allocated(),
        "peak_reserved": torch.cuda.max_memory_reserved(),
        "rgb_cache": "uint8 rounded decoded RGB, re-encoded independently by each scorer",
        "specified_action_normalized_L1_reverse_sensitivity_first_batch": sensitivity_sum,
        "representative_indices": selected, "representative_layout": "current primary,wrist | predicted primary,wrist | real primary,wrist",
    }
    dump(out / "cache.json", report)
    log("RGB_cache_complete", **report)


if __name__ == "__main__":
    main()
