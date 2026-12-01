"""Specified existing candidate -> official sampler -> decoded two-camera RGB."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from consequence_data import ConsequenceData
from consequence_train import gpu_entry
from generation_runtime import CFG, Generator


def load_adapter(generator, state, checkpoint):
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    condition = next(c for c in CFG["conditions"] if c["name"] == saved["name"])
    adapter = generator.attach(condition["structure"], state)
    adapter.load_state_dict(saved["model"], strict=True)
    return saved


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    device = gpu_entry()
    data = ConsequenceData(load_cache=False)
    if args.candidate not in data.index["candidate_ids"]:
        raise ValueError("Candidate is outside the established train/eval whitelist")
    candidate = data.candidates[args.candidate]
    generator = Generator(candidate)
    state = generator.state(candidate)
    saved = load_adapter(generator, state, args.checkpoint) if args.checkpoint else None
    latent = generator.generate(state, generator.action(candidate))
    rgb = generator.rgb(state, latent)
    args.output.mkdir(parents=True, exist_ok=True)
    for camera, image in zip(("primary", "wrist"), rgb):
        Image.fromarray(image).save(args.output / f"{camera}.png")
    np.savez_compressed(args.output / "prediction.npz", rgb=rgb,
                        future_latent=latent[:, :, generator.slots(state)].float().cpu().numpy())
    (args.output / "inference.json").write_text(json.dumps(dict(
        candidate_id=args.candidate, checkpoint=str(args.checkpoint), device=device,
        step=saved["step"] if saved else None, frozen=generator.check_frozen(),
        horizon=16, seed=195, sampling_steps=1), indent=2))


if __name__ == "__main__":
    main()
