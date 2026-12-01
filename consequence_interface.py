"""Validate external candidates at both future denoise and actual DiT inputs."""
import copy
import json
from pathlib import Path
import subprocess
import sys
import time

import h5py
import numpy as np
from PIL import Image
import torch

from consequence_storage import ROOT, dump, sha

LEGACY = Path("/home/duankaidi/expierence/CureWM")
sys.path.insert(0, str(LEGACY / "scripts"))
sys.path.insert(0, str(LEGACY / "third_party/cosmos-policy"))
from diagnosis_runtime import FUTURE_KEYS
from model_runtime import load_runtime
from model_worker import read_hdf_observation


def lines(name):
    return [json.loads(line) for line in (ROOT / name).read_text().splitlines()]


@torch.inference_mode()
def predict(runtime, candidate, seed=195):
    from cosmos_policy.models.policy_text2world_model import replace_latent_with_action_chunk
    cfg, model, _, stats, utils = runtime
    total_started = time.monotonic()
    obs = read_hdf_observation(candidate["observation_path"], candidate["t"])
    with h5py.File(candidate["path"], "r") as h:
        raw = h["actions"][candidate["t"]:candidate["future_t"]].copy()
    immutable = raw.copy()
    low, high = np.asarray(stats["actions_min"]), np.asarray(stats["actions_max"])
    unclipped = 2 * (raw - low) / np.maximum(high - low, 1e-8) - 1
    normalized = np.clip(unclipped, -1, 1)
    if raw.shape != (16, 7) or int(cfg.chunk_size) != 16:
        raise RuntimeError("Action format mismatch")
    base = utils.get_action(
        cfg, model, stats, obs, candidate["language"], seed=seed,
        num_denoising_steps_action=5, generate_future_state_and_value_in_parallel=False,
    )
    initialization_seconds = time.monotonic() - total_started
    batch = copy.deepcopy(base["data_batch"])
    idx = int(batch["action_latent_idx"].item())
    future_indices = sorted({int(base["latent_indices"][key]) for key in FUTURE_KEYS
                             if int(base["latent_indices"][key]) >= 0})
    actions = torch.as_tensor(normalized[None], device=base["generated_latent"].device,
                              dtype=base["generated_latent"].dtype)
    injected = replace_latent_with_action_chunk(base["generated_latent"].clone(), actions,
                                               batch["action_latent_idx"])
    expected = injected[:, :, idx].clone()
    denoise_records, net_records = [], []
    original_denoise = model.denoise
    original_generate = model.generate_samples_from_batch
    generation_calls = []
    active = {}

    def generation(*args, **kwargs):
        actual = kwargs["previous_generated_latent"]
        error = float((actual[:, :, idx] - expected).abs().max())
        generation_calls.append({"previous_latent_max_error": error, "skip_vae": kwargs["skip_vae_encoding"]})
        if error != 0 or not kwargs["skip_vae_encoding"]:
            raise RuntimeError("Future generation is not using the injected candidate")
        return original_generate(*args, **kwargs)

    def denoise(xt, sigma, condition):
        error = float((condition.gt_frames[:, :, idx] - expected.to(condition.gt_frames)).abs().max())
        mask_min = float(condition.condition_video_input_mask_B_C_T_H_W[:, :, idx].min())
        future_mask_max = float(condition.condition_video_input_mask_B_C_T_H_W[:, :, future_indices].max())
        record = {
            "condition_slot_max_error": error, "mask_min": mask_min,
            "use_video_condition": bool(condition.use_video_condition),
            "sigma_conditional": float(model.config.sigma_conditional),
            "future_condition_mask_max": future_mask_max,
        }
        denoise_records.append(record)
        if error != 0 or mask_min != 1 or future_mask_max != 0 or not condition.use_video_condition:
            raise RuntimeError("Actual future denoise condition ignores or changes candidate")
        active["expected_net"] = expected.to(xt.dtype) / model.config.sigma_data
        return original_denoise(xt, sigma, condition)

    def net_input(module, args, kwargs):
        x = kwargs["x_B_C_T_H_W"]
        error = float((x[:, :, idx] - active["expected_net"].to(x)).abs().max())
        net_records.append({"actual_net_slot_max_error": error, "dtype": str(x.dtype)})
        if error != 0:
            raise RuntimeError("Candidate differs at actual DiT input")
        if "actual_net_condition" not in active:
            active["actual_net_condition"] = x[:, :, idx].float().cpu().numpy()

    model.denoise = denoise
    model.generate_samples_from_batch = generation
    hook = model.net.register_forward_pre_hook(net_input, with_kwargs=True)
    started = time.monotonic()
    try:
        future = utils.get_future_state_prediction(
            cfg, model, data_batch=batch, generated_latent_with_action=injected,
            orig_clean_latent_frames=base["orig_clean_latent_frames"].clone(),
            **{k: base["latent_indices"][k] for k in FUTURE_KEYS},
            seed=seed, num_denoising_steps_future_state=1,
        )
    finally:
        hook.remove()
        model.denoise = original_denoise
        model.generate_samples_from_batch = original_generate
    if len(generation_calls) != 1 or not denoise_records or not net_records:
        raise RuntimeError("Actual model path was not audited")
    rgb = np.stack([np.asarray(future["future_image_predictions"][key])
                    for key in ("future_image", "future_wrist_image")])
    if rgb.shape != (2, 224, 224, 3) or not np.isfinite(rgb).all() or rgb.min() < 0 or rgb.max() > 255:
        raise RuntimeError("Unexpected decoded RGB shape or values")
    if not np.array_equal(raw, immutable):
        raise RuntimeError("Input actions were mutated")
    return rgb, {
        "candidate_id": candidate["candidate_id"], "state_id": candidate["state_id"],
        "observation_path": candidate["observation_path"], "action_path": candidate["path"],
        "t": candidate["t"], "target_t": candidate["future_t"],
        "action_slot": idx, "action_shape": list(raw.shape), "action_dtype": str(raw.dtype),
        "injection_dtype": str(actions.dtype), "denoise": denoise_records, "net": net_records,
        "net_condition_divisor_sigma_data": float(model.config.sigma_data),
        "generation": generation_calls, "future_seconds": time.monotonic() - started,
        "initial_policy_and_observation_seconds": initialization_seconds,
        "total_query_seconds": time.monotonic() - total_started,
        "clipped_fraction": float(np.mean(unclipped != normalized)),
        "clip_max": float(np.max(np.abs(unclipped - normalized))),
        "normalized_to_injection_max_error": float(np.max(np.abs(normalized - actions[0].float().cpu().numpy()))),
        "rgb_shape": list(rgb.shape), "rgb_dtype": str(rgb.dtype), "camera_order": ["primary", "wrist"],
    }, {"raw": raw, "normalized_unclipped": unclipped, "normalized": normalized,
        "model_action_condition": expected.float().cpu().numpy(),
        "actual_net_condition": active["actual_net_condition"]}


def main():
    audit = json.loads((ROOT / "pair_audit.json").read_text())
    if audit["status"] != "qualified":
        raise RuntimeError("Strict pairing qualification gate has not passed")
    subprocess.run(["nvidia-smi"], check=True)
    if "CUDA_VISIBLE_DEVICES" not in __import__("os").environ:
        raise RuntimeError("Explicit single-GPU binding is required")
    device = __import__("os").environ["CUDA_VISIBLE_DEVICES"]
    if not device.isdigit():
        raise RuntimeError("Exactly one physical GPU index is required")
    occupied = subprocess.check_output(
        ["nvidia-smi", "-i", device, "--query-compute-apps=pid", "--format=csv,noheader"], text=True).strip()
    memory = int(subprocess.check_output(
        ["nvidia-smi", "-i", device, "--query-gpu=memory.used", "--format=csv,noheader,nounits"], text=True).strip())
    if occupied or memory > 100:
        raise RuntimeError("Selected GPU is occupied; leave existing processes untouched and wait")
    candidates = {c["candidate_id"]: c for c in lines("candidates.jsonl")}
    pairs = sorted((p for p in lines("pairs.jsonl") if p["split"] == "train"), key=lambda p: p["pair_id"])
    selected, groups = [], set()
    for p in pairs:
        if p["association_group"] not in groups:
            selected.append(p)
            groups.add(p["association_group"])
        if len(selected) == 2:
            break
    runtime = load_runtime(task=selected[0]["task"], language=candidates[selected[0]["candidate1"]]["language"])
    model = runtime[1]
    # The installed tokenizer wrappers are not nn.Modules, so traverse their VAE explicitly.
    frozen_roots = {"policy": model, "rgb_tokenizer": model.tokenizer.model.model}
    for module in frozen_roots.values():
        module.eval()
        # Upstream embedders replace train() with a no-op before calling eval().
        for child in module.modules():
            torch.nn.Module.train(child, False)
        module.requires_grad_(False)
    if any(child.training for module in frozen_roots.values() for child in module.modules()):
        raise RuntimeError("All frozen modules must enter eval before inference")

    def parameters():
        return {f"{root}.{name}": p for root, module in frozen_roots.items()
                for name, p in module.named_parameters()}

    def state_buffers():
        result = {f"{root}.{name}": b for root, module in frozen_roots.items()
                  for name, b in module.named_buffers()}
        tokenizer = model.tokenizer.model
        result.update({f"tokenizer_scaling.{name}": getattr(tokenizer, name)
                       for name in ("mean", "std", "img_mean", "img_std", "video_mean", "video_std")})
        result.update({f"tokenizer_scaling.scale{i}": b for i, b in enumerate(tokenizer.scale)})
        return result

    versions = {name: p._version for name, p in parameters().items()}
    buffers = {name: value.detach().cpu().clone() for name, value in state_buffers().items()}
    result = []
    for number, pair in enumerate(selected):
        first, second = candidates[pair["candidate1"]], candidates[pair["candidate2"]]
        rgb1, record1, arrays1 = predict(runtime, first)
        rgb2, record2, arrays2 = predict(runtime, second)
        repeated, record_repeat, _ = predict(runtime, first)
        np.savez_compressed(ROOT / f"interface_pair{number}_conditions.npz",
                            **{f"candidate1_{k}": v for k, v in arrays1.items()},
                            **{f"candidate2_{k}": v for k, v in arrays2.items()})
        for name, rgb in (("candidate1", rgb1), ("candidate2", rgb2)):
            Image.fromarray(np.concatenate(list(rgb), axis=1).astype(np.uint8)).save(ROOT / f"interface_pair{number}_{name}.png")
        result.append({
            "pair_id": pair["pair_id"], "first": record1, "second": record2, "repeat": record_repeat,
            "rgb_candidate_mean_abs": float(np.abs(rgb1.astype(float) - rgb2.astype(float)).mean()),
            "rgb_repeat_max_abs": float(np.abs(rgb1.astype(float) - repeated.astype(float)).max()),
            "injected_conditions_identical": bool(np.array_equal(arrays1["model_action_condition"], arrays2["model_action_condition"])),
            "model_inputs_identical": bool(np.array_equal(arrays1["actual_net_condition"], arrays2["actual_net_condition"])),
        })
    freeze_checks = {
        "changed_parameter_versions": {
            name: [versions.get(name), p._version]
            for name, p in parameters().items() if versions.get(name) != p._version
        },
        "parameter_names_changed": set(parameters()) != set(versions),
        "trainable_parameters": [name for name, p in parameters().items() if p.requires_grad],
        "training_modules": [f"{root}.{name}" for root, module in frozen_roots.items()
                             for name, m in module.named_modules() if m.training],
        "buffer_names_changed": set(state_buffers()) != set(buffers),
        "changed_buffers": [name for name, value in state_buffers().items()
                            if name in buffers and not torch.equal(value.cpu(), buffers[name])],
        "parameters_with_gradients": [name for name, p in parameters().items() if p.grad is not None],
    }
    dump("interface_attempt.json", {"pairs": result, "freeze_checks": freeze_checks,
                                  "implementation_sha256": sha(Path(__file__))})
    if any(freeze_checks.values()):
        raise RuntimeError(f"Generator freezing failed: {freeze_checks}")
    dump("interface_validation.json", {
        "status": "passed", "pairs": result, "seed": 195,
        "CUDA_VISIBLE_DEVICES": device,
        "torch_version": torch.__version__,
        "gpu_name": torch.cuda.get_device_name(0),
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
        "frozen_parameters": {root: sum(p.numel() for p in module.parameters())
                              for root, module in frozen_roots.items()},
        "trainable_parameters": sum(p.numel() for p in parameters().values() if p.requires_grad),
        "freeze_checks": freeze_checks,
        "eval_setup": "explicit_base_Module_train_false_for_upstream_disabled_train_embedders",
        "actual_condition_tolerance": 0, "normalization": "minmax_to_minus1_plus1_then_recorded_clipping",
        "horizon": 16, "target": "observation[t+16]", "ground_truth_future_in_conditions": False,
        "weights_sha256": sha(LEGACY / "models/libero/policy.pt"),
        "tokenizer_sha256": sha(LEGACY / "models/tokenizer/tokenizer.pth"),
        "normalization_sha256": sha(LEGACY / "models/libero/statistics.json"),
        "repo_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "legacy_repo_commit": subprocess.check_output(["git", "-C", str(LEGACY), "rev-parse", "HEAD"], text=True).strip(),
        "upstream_commit": subprocess.check_output(["git", "-C", str(LEGACY / "third_party/cosmos-policy"), "rev-parse", "HEAD"], text=True).strip(),
        "implementation_sha256": sha(Path(__file__)),
        "official_interface_files_sha256": {
            str(p): sha(p) for p in (
                LEGACY / "third_party/cosmos-policy/cosmos_policy/experiments/robot/cosmos_utils.py",
                LEGACY / "third_party/cosmos-policy/cosmos_policy/models/policy_video2world_model.py",
                LEGACY / "third_party/cosmos-policy/cosmos_policy/models/policy_text2world_model.py",
                LEGACY / "third_party/cosmos-policy/cosmos_policy/datasets/libero_dataset.py",
            )
        },
        "freeze": "all_requires_grad_false_eval_inference_mode_parameter_versions_and_buffers_unchanged_no_gradients",
        "interpretation": "Correct_injection_does_not_imply_action_sensitive_RGB_or_correct_physics",
    })


if __name__ == "__main__":
    main()
