"""Native FACT interface verification on the pinned official RoboTwin example."""
import argparse
import gc
import json
import os
from pathlib import Path
import resource
import sys
import time

import numpy as np
from PIL import Image
import torch

from common import ROOT, STORE, dump, log, sha, version

sys.path.insert(0, str(ROOT / ".cache/FACT_snapshot"))
from diffusers.models import AutoencoderKLWan
import diffusers
from world_action_model.models.transformer_wa_casual import CasualWorldActionTransformer
from world_action_model.pipeline.wa_pipeline import WAPipeline
from world_action_model.pipeline.utils import infer_robot_adapter_rank, extract_normalization_tensors, normalize_state, denormalize_value
from world_action_model.image_layouts import ROBOTWIN_VIEW_KEYS, build_robotwin_ref_tensor, infer_robotwin_main_view_size
from scripts.inference_server import _set_scheduler_flow_shift


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--offload", action="store_true")
    args = parser.parse_args()
    if not os.environ.get("CUDA_VISIBLE_DEVICES"):
        raise RuntimeError("Explicit GPU binding required")
    torch.set_num_threads(4)
    folder = STORE / "fact"
    assets = json.loads((folder / "assets.json").read_text())
    for name, digest in assets["files"].items():
        if sha(name) != digest:
            raise RuntimeError("Pinned FACT asset mismatch: " + name)
    scenario = json.loads((folder / "scenario.json").read_text())
    checkpoint = folder / "checkpoint/transformer"
    state = torch.load(checkpoint / "diffusion_pytorch_model.bin", map_location="cpu", mmap=True, weights_only=True)
    rank = infer_robot_adapter_rank(state)
    del state
    gc.collect()
    started = time.monotonic()
    model, loading = CasualWorldActionTransformer.from_pretrained(
        checkpoint, torch_dtype=torch.bfloat16, use_safetensors=False,
        low_cpu_mem_usage=True, local_files_only=True, robot_adapter_rank=rank,
        output_loading_info=True)
    if loading.get("missing_keys") or loading.get("unexpected_keys") or loading.get("mismatched_keys"):
        dump(folder / "loading_error.json", loading)
        raise RuntimeError("Transformer checkpoint keys do not match")
    model.eval()
    vae = AutoencoderKLWan.from_pretrained(folder / "base/vae", torch_dtype=torch.bfloat16,
                                         low_cpu_mem_usage=True, local_files_only=True).eval()
    cfg = json.loads((folder / "base/scheduler/scheduler_config.json").read_text())
    scheduler = getattr(diffusers, cfg["_class_name"]).from_config(cfg)
    index = json.loads((folder / "base/model_index.json").read_text())
    pipe = WAPipeline(tokenizer=None, text_encoder=None, transformer=model, vae=vae,
                      scheduler=scheduler, boundary_ratio=index.get("boundary_ratio"),
                      expand_timesteps=index.get("expand_timesteps", False))
    _set_scheduler_flow_shift(pipe, 3.0)
    if args.offload:
        pipe.enable_model_cpu_offload(gpu_id=0)
    else:
        pipe.to("cuda:0")
    stats = json.loads((folder / "checkpoint/norm_stats_delta.json").read_text())
    norm = extract_normalization_tensors(stats, torch.device("cuda:0"), 14, 14)
    current_state = torch.tensor(scenario["state"], device="cuda:0").float()[None]
    normalized_state = normalize_state(current_state, norm, mode="zscore").to(torch.bfloat16)
    views = {}
    for key, name in zip(ROBOTWIN_VIEW_KEYS, ("cam_high.png", "cam_left_wrist.png", "cam_right_wrist.png")):
        arr = np.asarray(Image.open(folder / "examples/beat_block_hammer" / name).convert("RGB"))
        views[key] = torch.from_numpy(arr.copy()).permute(2, 0, 1)
    reference = build_robotwin_ref_tensor(views, main_dst_size=infer_robotwin_main_view_size((384, 192)))
    prompt = torch.load(folder / "prompt.pt", map_location="cuda:0", weights_only=True)[None]
    common = dict(image=reference, state=normalized_state, prompt_embeds=prompt,
                  action_chunk=48, action_dim=14, height=192, width=384, num_frames=5,
                  num_inference_steps=20, guidance_scale=0., return_dict=False,
                  enable_prefix_cache=False)
    torch.cuda.synchronize()
    load_seconds = time.monotonic() - started
    expected, audits = None, []

    def check_candidate(module, positional, kwargs):
        actual = kwargs.get("gt_action")
        if expected is not None and actual is not None:
            audits.append(float((actual.float() - expected.float()).abs().max()))

    hook = model.register_forward_pre_hook(check_candidate, with_kwargs=True)
    torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode():
        begun = time.monotonic()
        _, action, _, _ = pipe(generator=torch.Generator("cuda:0").manual_seed(195),
                                action_only=True, skip_future_state_value=True, **common)
        torch.cuda.synchronize()
        proposal_seconds = time.monotonic() - begun
        if action.shape != (1, 48, 14) or not torch.isfinite(action).all():
            raise RuntimeError("Invalid native action proposal")
        expected = action.detach().clone()
        outputs, durations, values, action_repeat_errors = [], [], [], []
        for repeat in range(2):
            before = expected.clone()
            begun = time.monotonic()
            images, repeated_action, future_state, value = pipe(
                generator=torch.Generator("cuda:0").manual_seed(195),
                action_only=False, gt_action_condition=expected, **common)
            torch.cuda.synchronize()
            durations.append(time.monotonic() - begun)
            action_repeat_errors.append(float((repeated_action.float() - action.float()).abs().max()))
            if not torch.equal(before, expected):
                raise RuntimeError("Candidate action was mutated")
            if not all(torch.isfinite(x).all() for x in (images, future_state, value)):
                raise RuntimeError("Nonfinite native output")
            outputs.append(images.float().cpu())
            values.append(denormalize_value(value.float(), norm).cpu().tolist())
        if not audits or max(audits) != 0:
            raise RuntimeError("Specified action did not reach the native transformer unchanged")
    hook.remove()
    frames = ((outputs[0][0].permute(1, 2, 3, 0).numpy() + 1) * 127.5).round().clip(0, 255).astype(np.uint8)
    canvas = Image.new("RGB", (384 * len(frames), 192))
    for i, frame in enumerate(frames):
        canvas.paste(Image.fromarray(frame), (i * 384, 0))
    canvas.save(folder / "native_future.png")
    np.savez_compressed(folder / "native_outputs.npz", specified_action=expected.float().cpu().numpy(),
                        future_rgb=frames, native_value=np.asarray(values))
    result = {"status": "native_interface_verified", "scenario": scenario, "code": version(),
              "assets_sha256": sha(folder / "assets.json"), "loading": loading,
              "offload": args.offload, "load_seconds": load_seconds,
              "proposal_seconds": proposal_seconds, "fixed_future_seconds": durations,
              "repeat_rgb_max_abs": float((outputs[0] - outputs[1]).abs().max()),
              "repeat_proposed_action_max_abs": action_repeat_errors,
              "native_value": values, "specified_action_hook_calls": len(audits),
              "specified_action_max_error": max(audits), "frames_shape": list(frames.shape),
              "peak_allocated": torch.cuda.max_memory_allocated(),
              "peak_reserved": torch.cuda.max_memory_reserved(),
              "peak_process_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
              "failure_AUROC": None, "reason": "official example has no matching executed outcome labels"}
    dump(folder / "inference.json", result)
    log("FACT_native_inference_complete", **{k:v for k,v in result.items() if k not in ("code","scenario","loading")})


if __name__ == "__main__":
    main()
