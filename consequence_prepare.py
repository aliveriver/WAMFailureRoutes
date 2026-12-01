"""Post-interface action precision audit and train-only pure RGB encoder probe."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

import h5py
import numpy as np
import torch
import torch.nn.functional as F
import yaml

from consequence_storage import ROOT, dump, sha

LEGACY = Path("/home/duankaidi/expierence/CureWM")


def lines(name):
    return [json.loads(line) for line in (ROOT / name).read_text().splitlines()]


def interface():
    record = json.loads((ROOT / "interface_validation.json").read_text())
    if record["status"] != "passed":
        raise RuntimeError("Actual external-action interface gate is closed")
    return record


def normalized_actions(candidate, stats):
    with h5py.File(candidate["path"], "r") as h:
        raw = h["actions"][candidate["t"]:candidate["future_t"]].copy()
    low, high = np.asarray(stats["actions_min"]), np.asarray(stats["actions_max"])
    normalized = np.clip(2 * (raw - low) / np.maximum(high - low, 1e-8) - 1, -1, 1)
    if raw.shape != (16, 7):
        raise RuntimeError("Fixed full action horizon changed")
    return raw, normalized


def precision():
    verified = interface()
    protocol = yaml.safe_load(Path("consequence_protocol.yaml").read_text())
    stats = json.loads((LEGACY / "models/libero/statistics.json").read_text())
    # Injection is float32; the verified final DiT slot is bfloat16, sigma_data=1.
    records = [p[side] for p in verified["pairs"] for side in ("first", "second", "repeat")]
    if any(r["injection_dtype"] != "torch.float32" or
           r["net_condition_divisor_sigma_data"] != 1.0 or
           any(n["dtype"] != "torch.bfloat16" for n in r["net"]) for r in records):
        raise RuntimeError("Precision audit must match the observed injection and DiT arithmetic")
    candidates = {c["candidate_id"]: c for c in lines("candidates.jsonl")}
    pairs = lines("pairs.jsonl")
    used = {p[k] for p in pairs for k in ("candidate1", "candidate2")}
    hashes, bits = {}, {}
    for cid in sorted(used):
        _, normalized = normalized_actions(candidates[cid], stats)
        actual = torch.as_tensor(normalized, dtype=torch.float32).to(torch.bfloat16)
        compact = actual.view(torch.int16).numpy().copy()
        bits[cid] = compact
        hashes[cid] = hashlib.sha256(compact.tobytes()).hexdigest()
    # Check the compact representation against the actual saved DiT slots.
    for number, pair in enumerate(verified["pairs"]):
        with np.load(ROOT / f"interface_pair{number}_conditions.npz") as saved:
            for side, key in (("candidate1", "first"), ("candidate2", "second")):
                cid = pair[key]["candidate_id"]
                actual = saved[f"{side}_actual_net_condition"].reshape(-1)
                compact = torch.from_numpy(bits[cid]).view(torch.bfloat16).float().numpy().reshape(-1)
                expected = np.resize(compact, actual.shape)
                if not np.array_equal(expected, actual):
                    raise RuntimeError("Compact action precision does not reproduce actual DiT condition")
    excluded = [p["pair_id"] for p in pairs if np.array_equal(bits[p["candidate1"]], bits[p["candidate2"]])]
    excluded_set = set(excluded)
    eligible = [p for p in pairs if p["pair_id"] not in excluded_set]
    counts, qualified = {}, True
    for split in ("train", "eval"):
        ps = [p for p in eligible if p["split"] == split]
        ids = {p[k] for p in ps for k in ("candidate1", "candidate2")}
        sources = {o["source"] for cid in ids for o in candidates[cid]["occurrences"]}
        count = {
            "sources": len(sources), "association_groups": len({p["association_group"] for p in ps}),
            "states": len({p["state_id"] for p in ps}), "candidates": len(ids),
            "trajectories": len({o["path"] for cid in ids for o in candidates[cid]["occurrences"]}),
            "pairs": len(ps), "outcomes": dict(Counter(p["outcome"] for p in ps)),
            "near_pairs": sum(p["near"] for p in ps),
            "near_outcomes": dict(Counter(p["outcome"] for p in ps if p["near"])),
            "tasks": len({p["task"] for p in ps}),
            "unique_state_conditions": len({(candidates[cid]["state_id"], hashes[cid]) for cid in ids}),
            "same_family_same_severity_pairs": sum(
                len(p["families1"]) == len(p["families2"]) == 1 and
                p["families1"] == p["families2"] and len(p["severities1"]) == len(p["severities2"]) == 1
                and p["severities1"] == p["severities2"] for p in ps),
        }
        required = protocol["qualification"]
        count["qualification"] = {
            "sources": count["sources"] >= required[f"{split}_min_sources"],
            "groups": count["association_groups"] >= required[f"{split}_min_association_groups"],
            "states": count["states"] >= required[f"{split}_min_independent_states"],
            "mixed": count["outcomes"].get("mixed", 0) >= required[f"{split}_min_mixed_outcome_pairs"],
            "tasks": count["tasks"] >= required[f"{split}_min_tasks"],
        }
        counts[split] = count
        qualified = qualified and all(count["qualification"].values())
    report = {
        "status": "qualified" if qualified else "stopped_insufficient_pairs",
        "actual_input_dtype": "bfloat16", "injection_dtype": "float32", "sigma_data": 1.0,
        "condition_hash": "sha256_of_16x7_bfloat16_bits_after_float32_injection",
        "candidate_conditions": hashes, "excluded_pair_ids": excluded,
        "newly_excluded_pairs": len(excluded), "counts": counts,
        "near_threshold": json.loads((ROOT / "pair_audit.json").read_text())["near_threshold"],
        "near_rule": "original_label_independent_threshold_unchanged",
        "inputs": {name: sha(ROOT / name) for name in
                   ("pairs.jsonl", "candidates.jsonl", "interface_validation.json")},
        "code_sha256": sha(Path(__file__)), "test_opened": False,
    }
    dump("model_input_precision.json", report)
    print(json.dumps({k: v for k, v in report.items() if k not in ("candidate_conditions", "excluded_pair_ids")}, indent=2))


def frozen_runtime(runtime):
    roots = {"policy": runtime[1], "rgb_tokenizer": runtime[1].tokenizer.model.model}
    for module in roots.values():
        for child in module.modules():
            torch.nn.Module.train(child, False)
        module.requires_grad_(False)
    return roots


@torch.inference_mode()
def encode_rgb(runtime, rgb):
    images = np.asarray(rgb)
    if images.dtype != np.uint8 or images.shape[-3:] != (224, 224, 3):
        raise RuntimeError("Pure RGB encoder expects uint8 NHWC 224x224")
    x = torch.from_numpy(images.copy()).to(device="cuda", dtype=torch.float32)
    x = x.permute(0, 3, 1, 2).unsqueeze(2) / 127.5 - 1
    runtime[1].tokenizer.clear_cache()
    z = runtime[1].tokenizer.encode(x)
    if z.shape != (len(images), 16, 1, 28, 28) or not torch.isfinite(z).all():
        raise RuntimeError(f"Unexpected pure per-image RGB representation: {z.shape}")
    return F.avg_pool2d(z[:, :, 0], 2).cpu().numpy().astype(np.float32)


def encoder():
    interface()
    from consequence_interface import lines as read_lines
    import os
    subprocess.run(["nvidia-smi"], check=True)
    device = os.environ["CUDA_VISIBLE_DEVICES"]
    processes = subprocess.check_output(
        ["nvidia-smi", "-i", device, "--query-compute-apps=pid", "--format=csv,noheader"], text=True).strip()
    memory = int(subprocess.check_output(
        ["nvidia-smi", "-i", device, "--query-gpu=memory.used", "--format=csv,noheader,nounits"], text=True).strip())
    if not device.isdigit() or processes or memory > 100:
        raise RuntimeError("Encoder probe requires an idle explicitly bound single GPU")
    sys.path.insert(0, str(LEGACY / "scripts"))
    from model_runtime import load_runtime
    from model_worker import read_hdf_observation
    first = next(c for c in read_lines("candidates.jsonl") if c["split"] == "train" and c["success"] is not None)
    runtime = load_runtime(task=first["task"], language=first["language"])
    roots = frozen_runtime(runtime)
    params = {f"{k}.{n}": p._version for k, m in roots.items() for n, p in m.named_parameters()}
    buffers = {f"{k}.{n}": b.cpu().clone() for k, m in roots.items() for n, b in m.named_buffers()}
    obs = read_hdf_observation(first["observation_path"], first["t"])
    rgb = np.stack([obs["primary_image"], obs["wrist_image"]])
    started = time.monotonic()
    joint = encode_rgb(runtime, rgb)
    separate = np.concatenate([encode_rgb(runtime, image[None]) for image in rgb])
    repeated = encode_rgb(runtime, rgb)
    for k, m in roots.items():
        if any(p._version != params[f"{k}.{n}"] or p.requires_grad or p.grad is not None
               for n, p in m.named_parameters()) or any(child.training for child in m.modules()):
            raise RuntimeError("Frozen encoder or policy parameters/modes changed")
        if any(not torch.equal(b.cpu(), buffers[f"{k}.{n}"]) for n, b in m.named_buffers()):
            raise RuntimeError("Frozen encoder or policy buffer changed")
    if not np.array_equal(joint, repeated):
        raise RuntimeError("Pure image encoding is not repeatable")
    # Production encodes each camera independently; batch comparison is diagnostic.
    np.save(ROOT / "encoder_probe_train.npy", separate)
    dump("encoder_validation.json", {
        "status": "passed", "candidate_id": first["candidate_id"], "split": "train",
        "encoder": "installed_Wan2pt1_tokenizer_pure_RGB_encode_T_equals_1",
        "preprocessing": "uint8_RGB_to_float32_minus1_plus1_no_JPEG_or_augmentation",
        "production_camera_batch": 1, "feature_shape_per_camera": [16, 14, 14],
        "pooling": "average_2x2_stride2_on_28x28_latent_grid",
        "repeat_max_abs": float(np.abs(joint - repeated).max()),
        "camera_batch_vs_separate_max_abs": float(np.abs(joint - separate).max()),
        "no_mixed_condition_latents": True, "freeze": "both_roots_parameters_buffers_modes_gradients_unchanged",
        "seconds_for_five_camera_batch_calls": time.monotonic() - started,
        "tokenizer_sha256": interface()["tokenizer_sha256"], "interface_sha256": sha(ROOT / "interface_validation.json"),
        "code_sha256": sha(Path(__file__)), "CUDA_VISIBLE_DEVICES": device,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("precision", "encoder"))
    stage = parser.parse_args().stage
    precision() if stage == "precision" else encoder()
