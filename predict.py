"""Portable CPU inference using explicit normalized current inputs and fixed actions."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from model import Config, PixelWAM


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--inputs", required=True)
    p.add_argument("--output", required=True)
    args = p.parse_args()
    torch.set_num_threads(2)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = PixelWAM(Config(**checkpoint["config"])).eval()
    model.load_state_dict(checkpoint["model"], strict=True)
    with np.load(args.inputs, allow_pickle=False) as z:
        arrays = {k: z[k].copy() for k in ("current", "proprio", "language", "specified_action")}
    current = torch.from_numpy(arrays["current"]).float()
    if arrays["current"].dtype == np.uint8:
        current = current / 255
    proprio = torch.from_numpy(arrays["proprio"]).float()
    language = torch.from_numpy(arrays["language"]).float()
    action = torch.from_numpy(arrays["specified_action"]).float()
    before = action.clone()
    begun = time.monotonic()
    with torch.inference_mode():
        proposal = model.propose_action(current, proprio, language)
        rgb = model.predict_future(current, proprio, language, action)
        altered = model.predict_future(current, proprio, language, -action)
    if not torch.equal(action, before) or not torch.isfinite(rgb).all() or not torch.isfinite(proposal).all():
        raise RuntimeError("Invalid portable inference output")
    physical_proposal = proposal.numpy() * checkpoint["stats"]["action_std"] + checkpoint["stats"]["action_mean"]
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, proposed_normalized_action=proposal.numpy(),
                        proposed_physical_action=physical_proposal,
                        fixed_action_predicted_rgb=(rgb.numpy() * 255).round().clip(0, 255).astype(np.uint8))
    result = {"device": "CPU", "checkpoint_step": checkpoint["step"],
              "specified_action_unchanged": torch.equal(action, before),
              "future_shape": list(rgb.shape), "proposal_shape": list(proposal.shape),
              "normalized_action_sign_change_rgb_mean_abs": float((rgb - altered).abs().mean()),
              "three_interface_calls_seconds": time.monotonic() - begun,
              "input_convention": "current uint8 RGB; train-normalized proprio/actions; fixed cached task language"}
    path.with_suffix(".json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
