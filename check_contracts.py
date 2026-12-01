"""Critical data, information-flow, gradient, optimizer, and restoration checks."""
import io
import tempfile
from pathlib import Path

import h5py
import numpy as np
from PIL import Image
import torch

from common import STORE, dump, log
from data import exact_window, rgb_at
from model import Config, PixelWAM, Scorer, generation_loss


def main():
    torch.set_num_threads(2)
    torch.manual_seed(195)
    cfg = Config(size=32, patch=8, width=32, heads=4, encoder_layers=1, decoder_layers=1)
    model = PixelWAM(cfg).eval()
    current = torch.rand(2, 2, 3, 32, 32)
    proprio, language = torch.randn(2, 9), torch.randn(2, 1024)
    actions = torch.randn(2, 16, 7, requires_grad=True)
    future = torch.rand_like(current)
    proposal, pred = model(current, proprio, language, actions)
    proposal2, pred2 = model(current, proprio, language, -actions)
    checks = {}
    checks["proposal_no_specified_action_leak"] = torch.equal(proposal, proposal2)
    checks["public_proposal_matches_joint"] = torch.equal(proposal, model.propose_action(current, proprio, language))
    checks["public_future_matches_joint"] = torch.equal(pred, model.predict_future(current, proprio, language, actions))
    checks["specified_action_affects_RGB"] = float((pred - pred2).abs().max()) > 1e-7
    grad = torch.autograd.grad(pred.sum(), actions, retain_graph=True)[0]
    checks["nonzero_specified_action_gradient"] = float(grad.abs().max()) > 0
    checks["valid_rgb_shape_range"] = pred.shape == future.shape and bool(((pred >= 0) & (pred <= 1)).all())
    # Failure-only samples give zero proposal-head gradient.
    loss, _ = generation_loss(proposal, pred, actions.detach(), future, torch.zeros(2))
    loss.backward()
    checks["failure_not_imitation"] = float(model.action_out.weight.grad.abs().sum()) == 0
    model.zero_grad()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    before = model.rgb_out.weight.detach().clone()
    loss, _ = generation_loss(*model(current, proprio, language, actions.detach()),
                              actions.detach(), future, torch.ones(2))
    loss.backward()
    checks["full_backward_finite"] = all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
    optimizer.step()
    checks["optimizer_updates"] = not torch.equal(before, model.rgb_out.weight)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "checkpoint.pt"
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict()}, path)
        restored = PixelWAM(cfg).eval()
        new_optimizer = torch.optim.AdamW(restored.parameters(), lr=1e-3)
        state = torch.load(path, weights_only=True)
        restored.load_state_dict(state["model"])
        new_optimizer.load_state_dict(state["optimizer"])
        a = model(current, proprio, language, actions.detach())
        b = restored(current, proprio, language, actions.detach())
        checks["checkpoint_output_exact"] = all(torch.equal(x, y) for x, y in zip(a, b))
        for net, opt in ((model, optimizer), (restored, new_optimizer)):
            opt.zero_grad()
            out = net(current, proprio, language, actions.detach())
            l, _ = generation_loss(*out, actions.detach(), future, torch.ones(2))
            l.backward()
            opt.step()
        checks["optimizer_resume_exact"] = all(torch.equal(a, b) for a, b in zip(model.parameters(), restored.parameters()))
        hdf = Path(tmp) / "boundary.hdf5"
        with h5py.File(hdf, "w") as h:
            h["actions"] = np.zeros((16, 7))
            for key in ("primary_images_jpeg", "wrist_images_jpeg"):
                jpg = io.BytesIO()
                Image.fromarray(np.full((32, 32, 3), 230, np.uint8)).save(jpg, format="JPEG")
                h["terminal_" + key] = np.frombuffer(jpg.getvalue(), np.uint8)
            checks["exact_terminal_endpoint"] = exact_window(h, 0) == 16 and rgb_at(h, 16, 32).mean() > 225
            try:
                exact_window(h, 1)
                checks["short_horizon_rejected"] = False
            except ValueError:
                checks["short_horizon_rejected"] = True
    for group in ("V", "R"):
        scorer = Scorer(group, cfg).eval()
        a = scorer(current, proprio, language, actions, future)
        b = scorer(current, proprio, language, -actions * 100, future)
        checks[group + "_no_action_path"] = torch.equal(a, b)
    checks = {key: bool(value) for key, value in checks.items()}
    dump(STORE / "contracts.json", {"checks": checks, "passed": all(checks.values()),
                                   "device": "CPU", "purpose": "engineering validation, no research performance claim"})
    log("contracts", passed=all(checks.values()), checks=checks)
    if not all(checks.values()):
        raise RuntimeError("Contract check failed")


if __name__ == "__main__":
    main()
