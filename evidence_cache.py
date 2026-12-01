"""Pinned official DINO encoder and shared current, predicted, exact-real caches."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import h5py
import numpy as np
from PIL import Image
import torch

from common import sha
from consequence_data import ConsequenceData
from consequence_train import gpu_entry
from data import exact_window, rgb_at
from evidence_data import CFG, ROOT, PREVIOUS, audit_inputs, record


def real_rgb(candidate):
    with h5py.File(candidate["path"], "r") as h:
        end = exact_window(h, candidate["t"])
        if end != candidate["future_t"]:
            raise RuntimeError("Candidate future time differs from exact t+16")
        return rgb_at(h, end).transpose(0, 2, 3, 1)


def prepare():
    data = audit_inputs()
    rows, missing, terminals = [], [], 0
    # Only the established train/eval candidate whitelist is traversed.
    for cid in data.index["candidate_ids"]:
        candidate = data.candidates[cid]
        try:
            with h5py.File(candidate["path"], "r") as h:
                end = exact_window(h, candidate["t"])
                if candidate["split"] not in ("train", "eval") or end != candidate["future_t"]:
                    raise RuntimeError("Invalid source split or time alignment")
                image = rgb_at(h, end)
                terminals += int(end == len(h["actions"]))
                rows.append(dict(candidate_id=cid, path=candidate["path"], t=candidate["t"],
                                 future_t=end, terminal=end == len(h["actions"]),
                                 rgb_sha256=__import__("hashlib").sha256(image.tobytes()).hexdigest()))
        except (ValueError, IndexError, OSError) as exc:
            missing.append(dict(candidate_id=cid, reason=str(exc)))
    record("real_alignment.json", dict(status="passed" if not missing else "incomplete",
                                       candidates=len(rows), terminals=terminals, missing=missing, rows=rows,
                                       rule="observation[t+16]; terminal iff t+16 == len(actions)",
                                       no_success_steps_used=True))
    if missing:
        raise RuntimeError(f"Exact real future missing for {len(missing)} candidates")
    counts = [len(data.index["states"]), len(data.index["condition_keys"]), len(data.index["candidate_ids"])]
    estimated = sum(counts) * 2 * 257 * 384 * 4
    if estimated > 12 * 2**30 or shutil.disk_usage(ROOT).free - estimated < 30 * 2**30:
        raise RuntimeError("Storage budget cannot support planned shared float32 caches")
    record("cache_plan.json", dict(counts=counts, float32_feature_bytes=estimated,
                                   free_bytes_before=shutil.disk_usage(ROOT).free,
                                   shared=True, no_copied_RGB=True))
    print(json.dumps(dict(status="prepared", counts=counts, float32_feature_bytes=estimated)), flush=True)


def load_encoder():
    assets = ROOT / "assets"
    source = assets / "dinov2"
    revision = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
    weights = assets / "dinov2_vits14_pretrain.pth"
    if revision != CFG["encoder"]["revision"] or sha(weights) != CFG["encoder"]["weights_sha256"]:
        raise RuntimeError("Pinned official encoder source/weights differ")
    sys.path.insert(0, str(source))
    from dinov2.hub.backbones import dinov2_vits14
    from dinov2.data.transforms import make_classification_eval_transform
    model = dinov2_vits14(pretrained=False)
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    model.requires_grad_(False).eval().cuda()
    transform = make_classification_eval_transform(resize_size=224, crop_size=224)
    return model, transform


@torch.inference_mode()
def encode(model, transform, images):
    # Fixed camera batch=1 avoids batch-dependent encoder numerics.
    result = []
    for image in images:
        x = transform(Image.fromarray(image))[None].cuda()
        output = model.forward_features(x)
        tokens = torch.cat((output["x_norm_clstoken"][:, None], output["x_norm_patchtokens"]), 1)
        if tokens.shape != (1, 257, 384) or not torch.isfinite(tokens).all():
            raise RuntimeError("DINO normalized CLS/patch output invalid")
        result.append(tokens[0].cpu().numpy())
    return np.stack(result)


def build():
    device = gpu_entry()
    if json.loads((ROOT / "real_alignment.json").read_text())["status"] != "passed":
        raise RuntimeError("Exact real-future asset gate closed")
    data = ConsequenceData(load_cache=False)
    model, transform = load_encoder()
    versions = {k: p._version for k, p in model.named_parameters()}
    started = time.monotonic()
    with h5py.File(PREVIOUS / "shared_cache.h5", "r") as h:
        fit = data.partition("primary", "fit")
        state_row = data.current_rows[fit[0]["state_id"]]
        probe = h["current_rgb"][state_row]
        first, repeated = encode(model, transform, probe), encode(model, transform, probe)
        reversed_cameras = encode(model, transform, probe[::-1].copy())[::-1]
        if not np.array_equal(first, repeated) or not np.array_equal(first, reversed_cameras):
            raise RuntimeError("DINO repeatability/camera order probe failed")
        record("encoder_probe.json", dict(status="passed", train_only=True, shape=list(first.shape),
                                          repeated_max_abs=float(np.max(np.abs(first-repeated))),
                                          camera_order_max_abs=float(np.max(np.abs(first-reversed_cameras))),
                                          peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                                          all_parameters_frozen=not any(p.requires_grad for p in model.parameters()),
                                          all_modules_eval=not any(m.training for m in model.modules()),
                                          cache_dtype="float32", encoder_dtype="float32"))
        sources = (("current", len(data.index["states"])), ("predicted", len(data.index["condition_keys"])),
                   ("real", len(data.index["candidate_ids"])))
        for kind, count in sources:
            path, done_path = ROOT / f"{kind}.npy", ROOT / f"{kind}_done.npy"
            if path.exists():
                array = np.lib.format.open_memmap(path, mode="r+")
                done = np.lib.format.open_memmap(done_path, mode="r+")
            else:
                array = np.lib.format.open_memmap(path, mode="w+", dtype=np.float32, shape=(count, 2, 257, 384))
                done = np.lib.format.open_memmap(done_path, mode="w+", dtype=bool, shape=(count,))
                done[:] = False
                done.flush()
            for row in range(count):
                if done[row]:
                    continue
                if kind == "real":
                    rgb = real_rgb(data.candidates[data.index["candidate_ids"][row]])
                else:
                    rgb = h["current_rgb" if kind == "current" else "future_rgb"][row]
                array[row] = encode(model, transform, rgb)
                # Flush features before publishing completion for crash-safe recovery.
                if (row + 1) % 100 == 0 or row + 1 == count:
                    array.flush()
                    done[:row + 1] = True
                    done.flush()
                    print(json.dumps(dict(cache=kind, completed=row + 1, total=count,
                                          seconds=time.monotonic() - started)), flush=True)
            if not np.isfinite(array).all():
                raise RuntimeError("Nonfinite persisted encoder cache")
            array.flush()
            del array, done
    if any(p.requires_grad or p.grad is not None or p._version != versions[k] for k, p in model.named_parameters()):
        raise RuntimeError("Frozen DINO encoder mutated")
    record("encoder_cache.json", dict(
        status="passed", seconds=time.monotonic() - started, device=device,
        encoder=CFG["encoder"], parameters=sum(p.numel() for p in model.parameters()),
        features={kind: dict(rows=count, sha256=sha(ROOT / f"{kind}.npy"),
                             bytes=(ROOT / f"{kind}.npy").stat().st_size) for kind, count in sources},
        previous_cache_sha256=json.loads((ROOT / "inputs.json").read_text())["previous_cache_sha256"],
        frozen_DINO_unchanged=True, Cosmos_and_Wan_not_loaded=True,
        torch=torch.__version__, torchvision=__import__("torchvision").__version__,
        peak_allocated_bytes=torch.cuda.max_memory_allocated(), CUDA_VISIBLE_DEVICES=os.environ["CUDA_VISIBLE_DEVICES"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("prepare", "build"))
    torch.set_num_threads(4)
    {"prepare": prepare, "build": build}[parser.parse_args().stage]()
