"""Resident frozen Cosmos subprocess. The module itself has no GPU imports."""
import json
from pathlib import Path
import sys
import traceback


def emit(value):
    print("@@RESULT@@" + json.dumps(value), flush=True)


def main():
    import numpy as np
    import torch
    legacy = Path("/home/duankaidi/expierence/CureWM")
    sys.path[:0] = [str(legacy / "scripts"), str(legacy / "third_party/cosmos-policy")]
    from model_runtime import load_runtime
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = True
    cfg, model, _, stats, utils = load_runtime()
    roots = [model, model.tokenizer.model.model]
    versions = []
    for root in roots:
        root.requires_grad_(False)
        for module in root.modules():
            module.training = False
        versions.extend((parameter, parameter._version) for parameter in root.parameters())
    buffer_versions = [(buffer, buffer.clone()) for root in roots for buffer in root.buffers()]
    emit({"ready": True, "cfg": vars(cfg), "device": torch.cuda.get_device_name(0),
          "frozen_parameters": sum(p.numel() for p, _ in versions)})
    for line in sys.stdin:
        try:
            request = json.loads(line)
            if request.get("shutdown"):
                break
            with np.load(request["observation"]) as handle:
                observation = {key: handle[key] for key in handle.files}
            if set(observation) != {"primary_image", "wrist_image", "proprio"}:
                raise ValueError("Unexpected model-visible field")
            import time
            started = time.monotonic()
            torch.cuda.reset_peak_memory_stats()
            with torch.inference_mode():
                result = utils.get_action(cfg, model, stats, observation, request["language"],
                                          seed=request["seed"], randomize_seed=False,
                                          num_denoising_steps_action=5,
                                          generate_future_state_and_value_in_parallel=False)
            actions = np.asarray(result["actions"], dtype=np.float64).reshape(16, 7)
            # OSC_POSE clips normalized control inputs to [-1,1]. Save the exact
            # commands delivered to env.step, and derive model input from these.
            executed = np.clip(actions, -1, 1)
            low, high = np.asarray(stats["actions_min"]), np.asarray(stats["actions_max"])
            model_action = np.clip(2 * (executed - low) / np.maximum(high - low, 1e-8) - 1, -1, 1).astype(np.float32)
            raw_model = utils.extract_action_chunk_from_latent_sequence(
                result["generated_latent"], action_shape=(16, 7),
                action_indices=result["data_batch"]["action_latent_idx"]).float().cpu().numpy()[0]
            if any(p.requires_grad or p.grad is not None or p._version != version for p, version in versions):
                raise RuntimeError("Frozen model parameter changed")
            if any(not torch.equal(value, saved) for value, saved in buffer_versions):
                raise RuntimeError("Frozen model buffer changed")
            if not all(np.isfinite(value).all() for value in (actions, executed, model_action, raw_model)):
                raise ValueError("Nonfinite action output")
            np.savez_compressed(request["output"], raw_actions=actions, executed_actions=executed,
                                model_actions=model_action, raw_model_actions=raw_model,
                                model_bfloat16_bits=torch.tensor(model_action).bfloat16().view(torch.int16).numpy())
            torch.cuda.synchronize()
            emit({"output": request["output"], "seconds": time.monotonic() - started,
                  "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                  "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
                  "frozen_parameters_unchanged": True, "optimizer_updates": 0})
        except Exception:
            emit({"error": traceback.format_exc()})


if __name__ == "__main__":
    main()
