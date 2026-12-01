"""One shared decoded-RGB/feature/native-value cache for all frozen readouts."""
import copy
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

import h5py
import numpy as np
import torch
import yaml

from consequence_interface import FUTURE_KEYS, predict, load_runtime, read_hdf_observation
from consequence_pairs import fingerprint
from consequence_prepare import encode_rgb, frozen_runtime, normalized_actions, interface, lines
from consequence_storage import ROOT, dump, sha


def state_digest(base):
    digest = hashlib.sha256()

    def visit(value):
        if isinstance(value, torch.Tensor):
            digest.update(str((value.shape, value.dtype)).encode())
            digest.update(value.detach().contiguous().reshape(-1).view(torch.uint8).cpu().numpy().tobytes())
        elif isinstance(value, np.ndarray):
            digest.update(str((value.shape, value.dtype)).encode())
            digest.update(value.tobytes())
        elif isinstance(value, dict):
            for key in sorted(value):
                digest.update(str(key).encode())
                visit(value[key])
        elif isinstance(value, (tuple, list)):
            for item in value:
                visit(item)
        elif value is None or isinstance(value, (str, int, float, bool)):
            digest.update(repr(value).encode())
        else:
            raise TypeError(f"Unexamined mutable base type: {type(value)}")

    for key in ("data_batch", "generated_latent", "orig_clean_latent_frames"):
        visit(base[key])
    return digest.hexdigest()


@torch.inference_mode()
def generate(runtime, base, candidate, native_value=True):
    from cosmos_policy.models.policy_text2world_model import replace_latent_with_action_chunk
    cfg, model, _, stats, utils = runtime
    started = time.monotonic()
    _, normalized = normalized_actions(candidate, stats)
    if fingerprint(normalized.astype(np.float32)) != candidate["model_action_sha256"]:
        raise RuntimeError("Cached candidate no longer matches audited normalization")
    batch = copy.deepcopy(base["data_batch"])
    actions = torch.as_tensor(normalized[None], dtype=base["generated_latent"].dtype, device="cuda")
    injected = replace_latent_with_action_chunk(base["generated_latent"].clone(), actions,
                                               batch["action_latent_idx"])
    idx = int(batch["action_latent_idx"].item())
    expected = injected[:, :, idx].clone()
    future_indices = sorted({int(base["latent_indices"][key]) for key in FUTURE_KEYS
                             if int(base["latent_indices"][key]) >= 0})
    errors, calls = [], []
    original_denoise = model.denoise

    def denoise(xt, sigma, condition):
        error = float((condition.gt_frames[:, :, idx] - expected.to(condition.gt_frames)).abs().max())
        if (error != 0 or not condition.use_video_condition or
                float(condition.condition_video_input_mask_B_C_T_H_W[:, :, idx].min()) != 1 or
                float(condition.condition_video_input_mask_B_C_T_H_W[:, :, future_indices].max()) != 0):
            raise RuntimeError("Production future conditions differ from verified candidate")
        errors.append(error)
        return original_denoise(xt, sigma, condition)

    def net_input(module, args, kwargs):
        actual = kwargs["x_B_C_T_H_W"][:, :, idx]
        target = (expected / model.config.sigma_data).to(actual)
        error = float((actual - target).abs().max())
        if error != 0 or actual.dtype != torch.bfloat16:
            raise RuntimeError("Production actual DiT input changed")
        calls.append(error)

    model.denoise = denoise
    hook = model.net.register_forward_pre_hook(net_input, with_kwargs=True)
    try:
        future = utils.get_future_state_prediction(
            cfg, model, data_batch=batch, generated_latent_with_action=injected,
            orig_clean_latent_frames=base["orig_clean_latent_frames"].clone(),
            **{key: base["latent_indices"][key] for key in FUTURE_KEYS},
            seed=195, num_denoising_steps_future_state=1,
        )
    finally:
        hook.remove()
        model.denoise = original_denoise
    if not errors or not calls:
        raise RuntimeError("Production future did not traverse audited model calls")
    rgb = np.stack([np.asarray(future["future_image_predictions"][key])
                    for key in ("future_image", "future_wrist_image")])
    if rgb.shape != (2, 224, 224, 3) or rgb.dtype != np.uint8 or not np.isfinite(rgb).all():
        raise RuntimeError("Production decoded RGB invalid")
    future_seconds = time.monotonic() - started
    value_started = time.monotonic()
    value = utils.get_value_prediction(
        cfg, model, data_batch=copy.deepcopy(batch),
        future_state_samples_list=[sample.clone() for sample in future["future_state_samples_list"]],
        seed=195, num_denoising_steps_value=1,
    )["value_prediction"] if native_value else np.nan
    return rgb, value, {"future_seconds": future_seconds,
                        "native_value_seconds": time.monotonic() - value_started,
                        "denoise_calls": len(errors), "actual_DiT_calls": len(calls)}


def main():
    verified = interface()
    encoder_record = json.loads((ROOT / "encoder_validation.json").read_text())
    precision = json.loads((ROOT / "model_input_precision.json").read_text())
    protocol = yaml.safe_load(Path("consequence_protocol.yaml").read_text())
    if (encoder_record["status"] != "passed" or precision["status"] != "qualified"
            or protocol["status"] != "frozen_before_readout_implementation"):
        raise RuntimeError("Cache requires all gates and the frozen protocol")
    subprocess.run(["nvidia-smi"], check=True)
    device = os.environ["CUDA_VISIBLE_DEVICES"]
    if not device.isdigit():
        raise RuntimeError("Exactly one explicitly selected physical GPU required")
    processes = subprocess.check_output(
        ["nvidia-smi", "-i", device, "--query-compute-apps=pid", "--format=csv,noheader"], text=True).strip()
    memory = int(subprocess.check_output(
        ["nvidia-smi", "-i", device, "--query-gpu=memory.used", "--format=csv,noheader,nounits"], text=True).strip())
    if processes or memory > 100:
        raise RuntimeError("Selected GPU occupied: do not start or interfere")
    candidates = {c["candidate_id"]: c for c in lines("candidates.jsonl")}
    excluded = set(precision["excluded_pair_ids"])
    pairs = [p for p in lines("pairs.jsonl") if p["pair_id"] not in excluded]
    used = sorted({p[key] for p in pairs for key in ("candidate1", "candidate2")})
    states = sorted({candidates[cid]["state_id"] for cid in used})
    task_ids = {task: i for i, task in enumerate(sorted({candidates[cid]["task"] for cid in used}))}
    groups, state_candidates = {}, {}
    for cid in used:
        c = candidates[cid]
        key = c["state_id"] + ":" + c["model_action_sha256"]
        groups.setdefault(key, []).append(cid)
        state_candidates.setdefault(c["state_id"], []).append(cid)
    condition_keys = sorted(groups)
    condition_index = {key: i for i, key in enumerate(condition_keys)}
    candidate_condition = {cid: condition_index[candidates[cid]["state_id"] + ":" + candidates[cid]["model_action_sha256"]]
                           for cid in used}
    index = {
        "states": states, "condition_keys": condition_keys, "candidate_to_condition": candidate_condition,
        "candidate_ids": used, "tasks": task_ids,
        "state_to_index": {sid: i for i, sid in enumerate(states)},
        "protocol_sha256": sha(Path("consequence_protocol.yaml")),
        "interface_sha256": sha(ROOT / "interface_validation.json"),
        "encoder_sha256": sha(ROOT / "encoder_validation.json"),
        "precision_sha256": sha(ROOT / "model_input_precision.json"),
        "cache_sharing": "identical_state_and_float32_injected_condition_across_candidates_models_seeds",
        "feature_shape": [2, 196, 16], "camera_order": ["primary", "wrist"],
    }
    index_path = ROOT / "cache_index.json"
    if index_path.exists() and json.loads(index_path.read_text()) != index:
        raise RuntimeError("Existing shared cache has a different immutable index")
    dump("cache_index.json", index)
    expected_bytes = (len(states) + len(condition_keys)) * (2 * 224 * 224 * 3 + 2 * 196 * 16 * 4)
    if expected_bytes > 8 * 2**30 or shutil.disk_usage(ROOT).free < 30 * 2**30 + expected_bytes:
        raise RuntimeError("Cache storage budget or reserve would be exceeded")
    first = candidates[verified["pairs"][0]["first"]["candidate_id"]]
    runtime = load_runtime(task=first["task"], language=first["language"])
    roots = frozen_runtime(runtime)
    parameter_versions = {f"{k}.{n}": p._version for k, m in roots.items() for n, p in m.named_parameters()}
    buffers = {f"{k}.{n}": b.cpu().clone() for k, m in roots.items() for n, b in m.named_buffers()}
    tokenizer = runtime[1].tokenizer.model
    scaling = {name: getattr(tokenizer, name).cpu().clone()
               for name in ("mean", "std", "img_mean", "img_std", "video_mean", "video_std")}
    scale_list = [value.cpu().clone() for value in tokenizer.scale]

    def base_for(c):
        obs = read_hdf_observation(c["observation_path"], c["t"])
        started = time.monotonic()
        base = runtime[4].get_action(
            runtime[0], runtime[1], runtime[3], obs, c["language"], seed=195,
            num_denoising_steps_action=5, generate_future_state_and_value_in_parallel=False)
        return base, obs, time.monotonic() - started

    reuse_checks = []
    for pair in verified["pairs"]:
        base, _, _ = base_for(candidates[pair["first"]["candidate_id"]])
        before = state_digest(base)
        for side in ("first", "second"):
            c = candidates[pair[side]["candidate_id"]]
            reused, _, _ = generate(runtime, base, c, native_value=False)
            fresh, _, _ = predict(runtime, c)
            error = int(np.abs(reused.astype(np.int16) - fresh.astype(np.int16)).max())
            if error != 0 or state_digest(base) != before:
                raise RuntimeError("Per-state initialization reuse differs from fresh verified calls")
            reuse_checks.append({"candidate_id": c["candidate_id"], "max_RGB_error": error, "base_unchanged": True})
    dump("base_reuse_validation.json", {"status": "passed", "train_only": True, "checks": reuse_checks,
                                      "protocol_sha256": index["protocol_sha256"], "code_sha256": sha(Path(__file__))})
    started = time.monotonic()
    with h5py.File(ROOT / "shared_cache.h5", "a") as h:
        for prefix, count in (("current", len(states)), ("future", len(condition_keys))):
            h.require_dataset(prefix + "_rgb", (count, 2, 224, 224, 3), np.uint8,
                              chunks=(1, 1, 224, 224, 3), compression="lzf")
            h.require_dataset(prefix + "_features", (count, 2, 196, 16), np.float32,
                              chunks=(1, 2, 196, 16))
            h.require_dataset(prefix + "_done", (count,), np.bool_, fillvalue=False)
        h.require_dataset("native_value", (len(condition_keys),), np.float32, fillvalue=np.nan)
        h.require_dataset("condition_seconds", (len(condition_keys), 3), np.float64)
        h.require_dataset("state_initialization_seconds", (len(states),), np.float64)
        h.require_dataset("raw_actions", (len(used), 16, 7), np.float64)
        for row, cid in enumerate(used):
            h["raw_actions"][row] = normalized_actions(candidates[cid], runtime[3])[0]
        completed_start = int(h["future_done"][:].sum())
        for si, sid in enumerate(states):
            keys = [key for key in condition_keys if key.startswith(sid + ":")]
            if h["current_done"][si] and all(h["future_done"][condition_index[key]] for key in keys):
                continue
            c = candidates[state_candidates[sid][0]]
            base, obs, initialization_seconds = base_for(c)
            immutable_base = state_digest(base)
            if not h["current_done"][si]:
                rgb = np.stack([obs["primary_image"], obs["wrist_image"]])
                features = np.concatenate([encode_rgb(runtime, image[None]) for image in rgb])
                h["current_rgb"][si] = rgb
                h["current_features"][si] = features.transpose(0, 2, 3, 1).reshape(2, 196, 16)
                h["state_initialization_seconds"][si] = initialization_seconds
                h["current_done"][si] = True
                h.flush()
            for key in keys:
                ci = condition_index[key]
                if h["future_done"][ci]:
                    continue
                representative = candidates[groups[key][0]]
                rgb, value, cost = generate(runtime, base, representative)
                encoding_started = time.monotonic()
                features = np.concatenate([encode_rgb(runtime, image[None]) for image in rgb])
                encoding_seconds = time.monotonic() - encoding_started
                if state_digest(base) != immutable_base:
                    raise RuntimeError("Candidate contaminated the shared state initialization")
                h["future_rgb"][ci] = rgb
                h["future_features"][ci] = features.transpose(0, 2, 3, 1).reshape(2, 196, 16)
                h["native_value"][ci] = value
                h["condition_seconds"][ci] = [cost["future_seconds"], encoding_seconds, cost["native_value_seconds"]]
                h["future_done"][ci] = True
                h.flush()
            done = int(h["future_done"][:].sum())
            dump("cache_status.json", {
                "status": "running", "completed_conditions": done, "total_conditions": len(condition_keys),
                "completed_states": int(h["current_done"][:].sum()), "total_states": len(states),
                "elapsed_seconds_this_session": time.monotonic() - started,
                "completed_at_session_start": completed_start, "expected_uncompressed_bytes": expected_bytes,
                "CUDA_VISIBLE_DEVICES": device, "pid": os.getpid(),
            })
            print(f"cache states={int(h['current_done'][:].sum())}/{len(states)} conditions={done}/{len(condition_keys)}", flush=True)
        for k, m in roots.items():
            if any(p._version != parameter_versions[f"{k}.{n}"] or p.requires_grad or p.grad is not None
                   for n, p in m.named_parameters()) or any(child.training for child in m.modules()):
                raise RuntimeError("Frozen generator/encoder parameters or modes changed during caching")
            if any(not torch.equal(b.cpu(), buffers[f"{k}.{n}"]) for n, b in m.named_buffers()):
                raise RuntimeError("Frozen generator/encoder buffers changed during caching")
        if (any(not torch.equal(getattr(tokenizer, name).cpu(), value) for name, value in scaling.items())
                or any(not torch.equal(a.cpu(), b) for a, b in zip(tokenizer.scale, scale_list))):
            raise RuntimeError("Tokenizer normalization changed during caching")
        if not h["current_done"][:].all() or not h["future_done"][:].all() or not np.isfinite(h["native_value"][:]).all():
            raise RuntimeError("Incomplete production shared cache")
        costs = h["condition_seconds"][:]
        init_seconds = float(h["state_initialization_seconds"][:].sum())
    dump("cache_status.json", {
        "status": "passed", "completed_conditions": len(condition_keys), "total_conditions": len(condition_keys),
        "completed_states": len(states), "candidates": len(used), "elapsed_seconds_this_session": time.monotonic() - started,
        "freeze": "both_roots_versions_modes_buffers_gradients_unchanged",
        "conditions": "all_actual_future_DiT_action_checks_exact_future_masks_zero",
        "base_reuse": "four_train_candidate_fresh_comparisons_exact_and_no_base_mutation",
        "index_sha256": sha(index_path), "shared_cache_sha256": sha(ROOT / "shared_cache.h5"),
        "code_sha256": sha(Path(__file__)), "protocol_sha256": index["protocol_sha256"],
        "CUDA_VISIBLE_DEVICES": device, "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(), "expected_uncompressed_bytes": expected_bytes,
        "shared_cache_bytes": (ROOT / "shared_cache.h5").stat().st_size,
        "generation_cost": {"sum_state_initialization_seconds": init_seconds,
                            "mean_future_seconds": float(costs[:, 0].mean()),
                            "mean_two_camera_encoding_seconds": float(costs[:, 1].mean()),
                            "mean_native_value_seconds": float(costs[:, 2].mean()),
                            "sum_condition_seconds": costs.sum(axis=0).tolist()},
        "test_opened": False,
    })


if __name__ == "__main__":
    main()
