"""Train-only engineering checks and frozen protocol inputs for pixel decoders."""
import argparse
from dataclasses import asdict
import hashlib
import io
import json
from pathlib import Path
import shutil

import numpy as np
import torch
from torch.nn import functional as F

from common import STORE, LEGACY, ROOT, dump, sha, source
from data import Windows, train_statistics
from model import Config, PixelWAM, backward_warp, generation_loss
from train import seed_all


def production_checks(out):
    manifest = json.loads((STORE / "manifest.json").read_text())
    rows = [r for r in manifest["windows"] if r["split"] == "train"]
    raw = Windows(rows, stats=train_statistics(rows))[0]
    b = {k: v.unsqueeze(0) for k, v in raw.items()}
    gradients, records, common = {}, {}, None
    for mode in ("A0", "A1", "A0_fast", "A1_raw", "B1"):
        seed_all(195)
        model = PixelWAM(Config(future_mode=mode))
        shared = {k: v.detach().clone() for k, v in model.state_dict().items()
                  if not k.startswith(("displacement_out", "blend_out"))}
        if common is None:
            common = shared
        assert all(torch.equal(v, common[k]) for k, v in shared.items())
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=.01)
        for step in range(3):
            optimizer.zero_grad(set_to_none=True)
            fixed = b["actions"].clone().requires_grad_(True)
            a, rgb = model(b["current"], b["proprio"], b["language"], fixed)
            if step == 0:
                initial_error = float((rgb.detach() - b["current"]).abs().max())
                assert initial_error < 3e-5
            loss = (rgb - b["future"]).abs().mean()
            loss.backward()
            assert model.action_out.weight.grad is None
            if step == 0:
                gradients[mode] = model.rgb_out.weight.grad.detach().clone()
            if step == 2:
                upstream = model.future_decoder[0].attn.q.weight.grad
                assert upstream.norm() > 0 and torch.isfinite(upstream).all()
                assert fixed.grad.norm() > 0 and torch.isfinite(fixed.grad).all()
                records[mode] = {"initial_max_copy_error": initial_error,
                                 "upstream_gradient_norm": float(upstream.norm()),
                                 "specified_action_gradient_norm": float(fixed.grad.norm())}
                if mode == "B1":
                    records[mode]["head_gradient_norms"] = {
                        name: float(getattr(model, name).weight.grad.norm())
                        for name in ("rgb_out", "displacement_out", "blend_out")}
                    assert all(v > 0 for v in records[mode]["head_gradient_norms"].values())
            optimizer.step()
        del model, optimizer
    assert torch.equal(gradients["A0"], gradients["A1"])
    assert torch.equal(gradients["A0_fast"], gradients["A1_raw"])
    dump(out / "production_checks.json", {"passed": True, "device": "CPU",
         "train_only": True, "image_size": 224, "backbone_width": 256, "generator_seed": 195,
         "shared_initialization_equal": True, "matched_initial_head_gradients": True,
         "checks": records, "test_content_opened": False})
    print(json.dumps(records), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--production", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(4)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.production:
        production_checks(args.out)
        return
    manifest = json.loads((STORE / "manifest.json").read_text())
    assert sha(STORE / "manifest.json") == "3710046fff99c3b0dc09ef256119c562b3844d3ba7453f7eea328efd576c4c35"
    train = [r for r in manifest["windows"] if r["split"] == "train"]
    evaluate = [r for r in manifest["windows"] if r["split"] == "eval"]
    assert len(train) == 3347 and len(evaluate) == 2751
    assert not ({source(r) for r in train} & {source(r) for r in evaluate})
    assert all(r["future_t"] == r["t"] + 16 for r in manifest["windows"] + manifest["queries"])
    locks = {str(f): sha(f) for f in (LEGACY / "outputs/diagnosis_full/E2").glob("*.test_claim.json")}
    assert locks and set(locks.values()) == {"95da0013e3342a6523eb4a08de81a8261ffb875ffce0cefea2e44386bbc2fbe0"}
    old = json.loads((STORE / "audit.json").read_text())
    assert locks == old["test_locks"]
    # Selection depends only on frozen metadata and includes success/failure per task.
    selected = []
    rows = manifest["queries"]
    for task in sorted({r["task"] for r in evaluate}):
        pairs = {}
        for i, r in enumerate(rows):
            if r["task"] == task and r["split"] == "eval":
                for key in r["pair_keys"]:
                    pairs.setdefault(key, {})[r["failure"]] = i
        _, pair = min(((k, v) for k, v in pairs.items() if set(v) == {0, 1}),
                      key=lambda kv: hashlib.sha256(kv[0].encode()).hexdigest())
        selected.extend([pair[0], pair[1]])
    stats = train_statistics(train)
    batch = [Windows(train, stats=stats)[i] for i in (0, len(train) // 2)]
    b = {k: torch.stack([v[k] for v in batch]) for k in batch[0]}
    cfg = Config(size=32, patch=8, width=32, heads=4, encoder_layers=1, decoder_layers=1)
    b["current"] = F.interpolate(b["current"].flatten(0, 1), (32, 32)).reshape(2, 2, 3, 32, 32)
    b["future"] = F.interpolate(b["future"].flatten(0, 1), (32, 32)).reshape(2, 2, 3, 32, 32)
    models, gradients, checks = {}, {}, {}
    for mode in ("A0", "A1", "A0_fast", "A1_raw", "B1"):
        seed_all(195)
        m = PixelWAM(Config(**{**asdict(cfg), "future_mode": mode}))
        models[mode] = m
        a, rgb = m(b["current"], b["proprio"], b["language"], b["actions"])
        assert torch.allclose(rgb, b["current"], atol=2e-6, rtol=0)
        ((rgb - b["future"]).abs().mean()).backward()
        gradients[mode] = m.rgb_out.weight.grad.clone()
        checks[mode] = {"initial_copy_max_error": float((rgb - b["current"]).abs().max().detach())}
    for left, right in (("A0", "A1"), ("A0_fast", "A1_raw")):
        assert torch.equal(gradients[left], gradients[right])
    template = models["A1"].state_dict()
    assert all(torch.equal(v, template[k]) for m in models.values()
               for k, v in m.state_dict().items() if k in template)
    for mode, m in models.items():
        opt = torch.optim.AdamW(m.parameters(), lr=1e-4)
        for step in range(3):
            opt.zero_grad(set_to_none=True)
            a, rgb = m(b["current"], b["proprio"], b["language"], b["actions"])
            loss, _ = generation_loss(a, rgb, b["actions"], b["future"], b["success"])
            loss.backward()
            if step == 2:
                grad = m.future_decoder[0].attn.q.weight.grad
                assert torch.isfinite(grad).all() and grad.abs().sum() > 0
                checks[mode]["upstream_gradient_norm_after_updates"] = float(grad.norm())
                if mode == "B1":
                    for branch in (m.rgb_out, m.displacement_out, m.blend_out):
                        assert torch.isfinite(branch.weight.grad).all() and branch.weight.grad.abs().sum() > 0
            opt.step()
        with torch.no_grad():
            a, rgb = m(b["current"], b["proprio"], b["language"], b["actions"])
            a2, rgb2 = m(b["current"], b["proprio"], b["language"], -b["actions"])
            assert torch.equal(a, a2) and not torch.equal(rgb, rgb2)
        buffer = io.BytesIO()
        torch.save({"model": m.state_dict(), "opt": opt.state_dict()}, buffer)
        buffer.seek(0)
        state = torch.load(buffer, weights_only=False)
        restored = PixelWAM(m.cfg)
        restored.load_state_dict(state["model"])
        opt2 = torch.optim.AdamW(restored.parameters(), lr=1e-4)
        opt2.load_state_dict(state["opt"])
        for network, optimizer in ((m, opt), (restored, opt2)):
            optimizer.zero_grad(set_to_none=True)
            a, rgb = network(b["current"], b["proprio"], b["language"], b["actions"])
            loss, _ = generation_loss(a, rgb, b["actions"], b["future"], b["success"])
            loss.backward()
            optimizer.step()
        assert all(torch.equal(v, restored.state_dict()[k]) for k, v in m.state_dict().items())
    # Full configured parameter initialization also agrees, including action head.
    full = {}
    for mode in ("A0", "A1", "B1"):
        seed_all(195)
        full[mode] = PixelWAM(Config(future_mode=mode))
    ref = full["A1"].state_dict()
    assert all(torch.equal(v, ref[k]) for mode in full for k, v in full[mode].state_dict().items() if k in ref)
    # Non-square images expose swapped dimensions; two distinct cameras expose mixing.
    image = torch.arange(2 * 3 * 8 * 12, dtype=torch.float32).reshape(1, 2, 3, 8, 12)
    flow = torch.zeros(1, 2, 2, 8, 12)
    assert torch.allclose(backward_warp(image, flow), image, atol=1e-4, rtol=0)
    flow[:, :, 0] = 1
    shifted = backward_warp(image, flow)
    assert torch.allclose(shifted[..., :-1], image[..., 1:], atol=1e-4, rtol=0)
    assert torch.allclose(shifted[..., -1], image[..., -1], atol=1e-4, rtol=0)
    flow.zero_()
    flow[:, :, 1] = -1
    shifted = backward_warp(image, flow)
    assert torch.allclose(shifted[..., 1:, :], image[..., :-1, :], atol=1e-4, rtol=0)
    # Gradient and coordinate behavior are also checked at production resolution.
    image = torch.rand(1, 2, 3, 224, 224)
    flow = torch.zeros(1, 2, 2, 224, 224, requires_grad=True)
    assert torch.allclose(backward_warp(image, flow), image, atol=3e-5, rtol=0)
    backward_warp(image, flow).square().mean().backward()
    assert torch.isfinite(flow.grad).all() and flow.grad.abs().sum() > 0
    result = {"passed": True, "checks": checks, "manifest_sha256": sha(STORE / "manifest.json"),
              "test_locks": locks, "test_content_opened": False,
              "source_counts": {"train": len({source(r) for r in train}), "eval": len({source(r) for r in evaluate})},
              "fixed_representative_indices": selected,
              "parameters": {k: sum(p.numel() for p in m.parameters()) for k, m in full.items()},
              "free_bytes": {str(p): shutil.disk_usage(p).free for p in (STORE, ROOT, args.out)},
              "historical_reference": "f08bb65 uses RGB head N(0,.001), incompatible with new zero-head paired baseline",
              "engineering_scope": "train-only gradient and exact optimizer resume checks use small network; full shared initialization and production warp also checked"}
    dump(args.out / "checks.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
