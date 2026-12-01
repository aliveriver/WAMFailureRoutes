"""Resident released policy; parallel generation and durable query latents."""

import json
import os
from pathlib import Path
import sys
import time
import traceback

import numpy as np
import torch

from model_runtime import ROOT, load_runtime


def emit(value):
    print("@@RESULT@@" + json.dumps(value), flush=True)


def main():
    runtime = load_runtime()
    cfg, model, _, stats, utils = runtime
    assert not cfg.ar_future_prediction and not cfg.ar_value_prediction
    emit({"ready": True, "config": vars(cfg), "cuda_visible_devices": os.environ["CUDA_VISIBLE_DEVICES"],
          "device": torch.cuda.get_device_name(0),
          "uuid": str(getattr(torch.cuda.get_device_properties(0), "uuid", "unavailable"))})
    for line in sys.stdin:
        try:
            request = json.loads(line)
            if request.get("shutdown"):
                break
            with np.load(request["observation"]) as data:
                obs = {k: data[k] for k in data.files}
            started = time.monotonic()
            torch.cuda.reset_peak_memory_stats()
            with torch.inference_mode():
                result = utils.get_action(
                    cfg, model, stats, obs, request["language"], seed=request["seed"],
                    randomize_seed=False, num_denoising_steps_action=5,
                    generate_future_state_and_value_in_parallel=True)
            actions = np.asarray(result["actions"]).reshape(16, 7)
            low, high = np.asarray(stats["actions_min"]), np.asarray(stats["actions_max"])
            normalized = np.clip(2 * (actions - low) / np.maximum(high - low, 1e-8) - 1, -1, 1)
            latent = result["generated_latent"]
            arrays = {
                "physical_actions": actions,
                "actions": normalized.astype(np.float32),
                "predicted": latent[:, :, 5:8].float().cpu().numpy().astype(np.float16),
                "current": latent[:, :, 1:4].float().cpu().numpy().astype(np.float16),
                "value": np.asarray(result["value_prediction"]),
            }
            if not all(np.isfinite(a).all() for a in arrays.values()):
                raise ValueError("Nonfinite policy output")
            output = Path(request["output"])
            output.parent.mkdir(parents=True, exist_ok=True)
            partial = output.with_suffix(".partial.npz")
            np.savez_compressed(partial, **arrays)
            partial.replace(output)
            torch.cuda.synchronize()
            emit({"artifact": str(output), "value": float(arrays["value"]),
                  "seconds": time.monotonic() - started,
                  "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                  "peak_reserved_bytes": torch.cuda.max_memory_reserved()})
        except Exception:
            emit({"error": traceback.format_exc()})


if __name__ == "__main__":
    main()
