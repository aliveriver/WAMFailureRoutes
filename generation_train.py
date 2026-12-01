"""Preflight, real two-candidate smoke, full validation and adapter training."""
import argparse
import copy
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np
import torch

from common import sha
from consequence_data import ConsequenceData, PairStream
from consequence_train import gpu_entry, seed_everything, rng_state, restore_rng, equal_tree
from generation_runtime import CFG, ROOT, PROTOCOL, Generator, record, save_torch


def code_identity():
    return {name: sha(Path(__file__).with_name(name)) for name in (
        "generation_protocol.yaml", "generation_models.py", "generation_runtime.py", "generation_train.py")}


def preflight():
    data = ConsequenceData(load_cache=False)
    partitions = {}
    groups = []
    for split in ("fit", "validation", "eval"):
        pairs = data.partition("primary", split)
        ids = sorted({p[k] for p in pairs for k in ("candidate1", "candidate2")})
        group_ids = sorted({p["association_group"] for p in pairs})
        partitions[split] = dict(groups=group_ids, states=len({p["state_id"] for p in pairs}),
                                 candidates=len(ids), pairs=len(pairs),
                                 mixed_pairs=sum(p["outcome"] == "mixed" for p in pairs),
                                 near_pairs=sum(p["near"] for p in pairs),
                                 near_mixed_pairs=sum(p["near"] and p["outcome"] == "mixed" for p in pairs))
        groups.append(set(group_ids))
    if any(groups[i] & groups[j] for i, j in ((0, 1), (0, 2), (1, 2))):
        raise RuntimeError("Existing association partitions overlap")
    previous = Path(CFG["data"]["previous_root"])
    evidence = Path(CFG["data"]["evidence_root"])
    alignment = json.loads((evidence / "real_alignment.json").read_text())
    if alignment["status"] != "passed" or len(alignment["rows"]) != len(data.index["candidate_ids"]):
        raise RuntimeError("Audited exact real-future manifest unavailable")
    conflicts = {}
    for cid in data.index["candidate_ids"]:
        c = data.candidates[cid]
        key = c["state_id"] + ":" + c["model_action_sha256"]
        conflicts.setdefault(key, []).append(cid)
    collisions = [dict(condition=key, candidates=ids,
                       episode_labels=[data.candidates[c]["success"] for c in ids])
                  for key, ids in conflicts.items() if len(ids) > 1]
    estimate = CFG["storage"]["estimated_new_GiB"] * 2**30
    ROOT.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(ROOT).free
    if free < estimate + CFG["storage"]["minimum_free_GiB"] * 2**30:
        raise RuntimeError("Insufficient storage for planned artifacts")
    record("preflight.json", dict(
        status="passed", partitions=partitions, original_manifests={f: sha(previous / f)
            for f in ("pairs.jsonl", "candidates.jsonl", "states.jsonl", "model_input_precision.json", "cache_index.json")},
        prior_alignment_sha256=sha(evidence / "real_alignment.json"),
        conditional_collisions=collisions, existing_precision_exclusions=data.precision["excluded_pair_ids"],
        free_bytes_before=free, estimated_new_bytes=estimate,
        test_opened=False, Data1_accessed=False, new_collection=False))
    packages = sorted([dict(name=p.metadata["Name"], version=p.version)
                       for p in importlib.metadata.distributions()], key=lambda p: p["name"].lower())
    if not packages:
        raise RuntimeError("Environment package inventory is empty")
    record("environment.json", dict(python=sys.version, executable=sys.executable, packages=packages,
                                    uv=subprocess.check_output(["/home/duankaidi/.local/bin/uv", "--version"], text=True).strip()))
    # These reset seeds are fixed before new evaluation. Actual initial-state
    # overlap validation remains a prerequisite if the closed-loop gate opens.
    tasks = sorted(data.tasks)
    record("closed_loop_manifest.json", dict(
        status="seed_list_fixed_initial_state_overlap_check_pending",
        rows=[dict(task=task, reset_seed=2026111000 + 100 * i + j)
              for i, task in enumerate(tasks) for j in range(10)],
        deployment=CFG["closed_loop"], actual_episodes_run=0))
    print(json.dumps(partitions), flush=True)


def optimizer_for(adapters):
    return torch.optim.AdamW(adapters.parameters(), **CFG["training"]["optimizer"], foreach=False)


def pair_update(generator, data, pairs, swaps, optimizer, seed):
    """Accumulate each candidate base graph separately, both effect graphs together."""
    optimizer.zero_grad(set_to_none=True)
    totals = dict(base=0., effect=0.)
    started = time.monotonic()
    for pair_index, (pair, swap) in enumerate(zip(pairs, swaps)):
        ids = [pair["candidate1"], pair["candidate2"]]
        if swap:
            ids.reverse()
        candidates = [data.candidates[cid] for cid in ids]
        state = generator.state(candidates[0])
        actions = [generator.action(c) for c in candidates]
        targets = [generator.target(c, state) for c in candidates]
        slots = generator.slots(state)
        # Independent noise streams keep base schedules identical across structures
        # and effect/no-effect conditions even when extra forwards are present.
        seed_everything(seed + pair_index * 17)
        condition, _ = generator.condition(state, actions[0])
        sigma, epsilon = generator.training_noise(state["latent"].shape, condition)
        for side in range(2):
            clean = state["clean"].float().clone()
            clean[:, :, slots] = targets[side]
            mean, std = generator.model.sde.marginal_prob(clean, sigma)
            noisy = mean + epsilon * std[:, None, :, None, None]
            prediction = generator.denoise(state, actions[side], noisy, sigma)[:, :, slots]
            weights = generator.model.get_per_sigma_loss_weights(sigma)[:, None, :, None, None]
            base = ((prediction.float() - targets[side]) ** 2 * weights).mean()
            (base / (2 * len(pairs))).backward()
            totals["base"] += float(base.detach()) / (2 * len(pairs))
        if generator.effect:
            shared = generator.noise(state, seed + 1000003 + pair_index) * generator.model.sde.sigma_max
            sigma_effect = torch.full((1, 1), generator.model.sde.sigma_max, device="cuda")
            predictions = [generator.denoise(state, action, shared, sigma_effect)[:, :, slots]
                           for action in actions]
            effect = ((predictions[1] - predictions[0] - (targets[1] - targets[0])) ** 2).mean()
            if getattr(generator, "inspect_effect", False):
                derivatives = torch.autograd.grad(effect, predictions, retain_graph=True)
                generator.effect_probe = dict(
                    gradient_norms=[float(g.norm()) for g in derivatives],
                    opposite_gradient_max_error=float((derivatives[0] + derivatives[1]).abs().max()),
                    identical_start=True, sigma=float(sigma_effect.item()),
                    sign="pred2_minus_pred1_minus_true2_plus_true1")
                if generator.effect_probe["opposite_gradient_max_error"] != 0:
                    raise RuntimeError("Intervention-effect branch gradient sign mismatch")
            (CFG["training"]["effect_weight"] * effect / len(pairs)).backward()
            totals["effect"] += float(effect.detach()) / len(pairs)
    gradients = {name: float(p.grad.float().norm()) if p.grad is not None else None
                 for name, p in generator.adapters.named_parameters()}
    norm = torch.nn.utils.clip_grad_norm_(generator.adapters.parameters(),
                                         CFG["training"]["gradient_clip"], error_if_nonfinite=True)
    optimizer.step()
    torch.cuda.synchronize()
    return dict(**totals, total=totals["base"] + CFG["training"]["effect_weight"] * totals["effect"],
                gradient_norm=float(norm), seconds=time.monotonic() - started,
                peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                peak_reserved_bytes=torch.cuda.max_memory_reserved()), gradients


@torch.no_grad()
def validate(generator, data):
    pairs = data.partition("primary", "validation")
    ids = sorted({p[k] for p in pairs for k in ("candidate1", "candidate2")},
                 key=lambda c: (data.candidates[c]["state_id"], c))
    total = 0.
    for cid in ids:
        candidate = data.candidates[cid]
        state = generator.state(candidate)
        target = generator.target(candidate, state)
        predicted = generator.generate(state, generator.action(candidate))
        total += float((predicted[:, :, generator.slots(state)] - target).square().mean())
    return dict(future_latent_MSE=total / len(ids), candidates=len(ids), free_generation=True)


def smoke():
    gpu = gpu_entry()
    data = ConsequenceData(load_cache=False)
    pair = data.partition("primary", "fit")[0]
    candidate = data.candidates[pair["candidate1"]]
    seed_everything(195)
    generator = Generator(candidate)
    state = generator.state(candidate, persist=False)
    record("runtime_layout.json", dict(
        net_class=type(generator.model.net).__name__, latent_shape=list(state["latent"].shape),
        batch_video_dtype=str(state["batch"]["video"].dtype),
        batch_video_range=[float(state["batch"]["video"].min()), float(state["batch"]["video"].max())],
        patch_spatial=generator.model.net.patch_spatial, patch_temporal=generator.model.net.patch_temporal,
        dit_width=generator.model.net.model_channels, blocks=len(generator.model.net.blocks),
        inference_sigma_max=generator.model.sde.sigma_max, inference_sigma_min=generator.model.sde.sigma_min,
        sde=vars(generator.model.sde), video_noise_multiplier=generator.model.video_noise_multiplier,
        scaling=generator.model.config.scaling, training_sde=vars(generator.training_sde),
        backend=dict(cudnn_deterministic=torch.backends.cudnn.deterministic,
                     cudnn_benchmark=torch.backends.cudnn.benchmark,
                     cudnn_allow_tf32=torch.backends.cudnn.allow_tf32,
                     matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32)),)
    action = generator.action(candidate)
    baseline = generator.generate(state, action, enabled=False)
    original_rgb = generator.rgb(state, baseline)
    results = {}
    for structure in ("ordinary", "difference"):
        seed_everything(195)
        adapter = generator.attach(structure, state)
        generator.effect = True
        generator.inspect_effect = True
        optimizer = optimizer_for(adapter)
        initial = {k: p.detach().cpu().clone() for k, p in adapter.named_parameters()}
        first = generator.generate(state, action)
        zero_error = float((first - baseline).abs().max())
        if zero_error != 0:
            raise RuntimeError(f"Zero initialized adapter changes original output: {zero_error}")
        records, gradients = [], []
        for step in range(4):
            values, grad = pair_update(generator, data, [pair], [False], optimizer, 195 + step * 100)
            records.append(values)
            gradients.append(grad)
            print(json.dumps(dict(structure=structure, smoke_step=step + 1, **values)), flush=True)
        updated = [k for k, p in adapter.named_parameters() if not torch.equal(p.detach().cpu(), initial[k])]
        if len(updated) != len(initial):
            raise RuntimeError(f"Some adapter tensors did not update: {set(initial) - set(updated)}")
        if any(v is None or not np.isfinite(v) for v in gradients[-1].values()):
            raise RuntimeError("Adapter internal/action gradients absent or nonfinite")
        action_gradient = [v for k, v in gradients[-1].items() if k.endswith("action_projection.weight")]
        if not all(v > 0 for v in action_gradient):
            raise RuntimeError("Internal action projection did not receive a nonzero gradient")
        predicted = generator.generate(state, action)
        repeated = generator.generate(state, action)
        rgb = generator.rgb(state, predicted)
        if not torch.equal(predicted, repeated) or np.array_equal(rgb, original_rgb):
            raise RuntimeError("Learned free RGB output is unchanged or irreproducible")
        # Candidate outputs have no opponent argument. Interleave a different candidate.
        generator.generate(state, generator.action(data.candidates[pair["candidate2"]]))
        isolation = float((generator.generate(state, action) - predicted).abs().max())
        if isolation != 0:
            raise RuntimeError("Interleaving opponent changed candidate prediction")
        state_before = copy.deepcopy(adapter.state_dict())
        optimizer_before = copy.deepcopy(optimizer.state_dict())
        rng = rng_state()
        path = ROOT / "smoke_resume.pt"
        save_torch(path, dict(model=state_before, optimizer=optimizer_before, rng=rng, step=4))
        expected, _ = pair_update(generator, data, [pair], [True], optimizer, 9195)
        expected_weights = copy.deepcopy(adapter.state_dict())
        saved = torch.load(path, map_location="cpu", weights_only=False)
        adapter.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        restore_rng(saved["rng"])
        actual, _ = pair_update(generator, data, [pair], [True], optimizer, 9195)
        if not equal_tree(adapter.state_dict(), expected_weights):
            raise RuntimeError("Resumed optimizer update differs from uninterrupted update")
        effective_pairs = data.partition("primary", "fit")[:CFG["training"]["effective_pairs"]]
        effective_step, _ = pair_update(generator, data, effective_pairs,
                                        [False] * len(effective_pairs), optimizer, 1195)
        state = generator.state(candidate, persist=False)
        difference_zero = None
        if structure == "difference":
            slots, current, reference, _, ref_action = adapter.context
            shape = adapter.grid
            features = torch.randn((1, 2, shape[2], shape[3], shape[4]), device="cuda")
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                _, delta = adapter.layers[0].components(features, current, reference, ref_action, ref_action)
            difference_zero = float(delta.abs().max())
            if difference_zero != 0:
                raise RuntimeError("Equal reference action yields nonzero explicit difference")
        disabled = generator.generate(state, action, enabled=False)
        if not torch.equal(disabled, baseline):
            raise RuntimeError("Disabling adapters does not restore original generation")
        adapter.enabled = True
        policy = generator.utils.get_action(
            generator.cfg, generator.model, generator.stats,
            __import__("generation_runtime").read_hdf_observation(candidate["observation_path"], candidate["t"]),
            candidate["language"], seed=195, num_denoising_steps_action=5,
            generate_future_state_and_value_in_parallel=False)
        if not np.array_equal(np.asarray(policy["actions"]), state["policy_actions"]):
            raise RuntimeError("Adapter altered the original action generation path")
        from PIL import Image
        for camera in range(2):
            Image.fromarray(rgb[camera]).save(ROOT / f"smoke_{structure}_{camera}.png")
            Image.fromarray(original_rgb[camera]).save(ROOT / f"smoke_original_{camera}.png")
        results[structure] = dict(parameter_count=sum(p.numel() for p in adapter.parameters()),
                                 updated_tensors=len(updated), tensors=len(initial), initial_output_max_error=zero_error,
                                 last_gradients=gradients[-1], steps=records, resumed_step_exact=True,
                                 RGB_mean_abs_change=float(np.abs(rgb.astype(float)-original_rgb).mean()),
                                 repeat_max_error=0, opponent_interleave_max_error=isolation,
                                 explicit_equal_action_difference=difference_zero, dit_grid=adapter.grid,
                                 original_policy_action_max_error=0, effect_gradient_probe=generator.effect_probe,
                                 effective_four_pair_update=effective_step)
    if max(r["parameter_count"] for r in results.values()) / min(r["parameter_count"] for r in results.values()) > 1.05:
        raise RuntimeError("Parameter counts differ by more than five percent")
    record("smoke.json", dict(status="passed", fit_pair=pair["pair_id"], device=gpu, results=results,
                              frozen=generator.check_frozen(), effect_both_branches_differentiable=True,
                              effect_start_has_no_true_future=True, actual_RGB_decoded=True))


def train(name, seed):
    if CFG["status"] != "frozen_before_formal_training":
        raise RuntimeError("Formal protocol not frozen")
    if json.loads((ROOT / "smoke.json").read_text())["status"] != "passed":
        raise RuntimeError("Real training smoke gate is closed")
    gpu = gpu_entry()
    condition = next(c for c in CFG["conditions"] if c["name"] == name)
    data = ConsequenceData(load_cache=False)
    fit = data.partition("primary", "fit")
    # Materialize once using a private NumPy state so model RNG cannot affect sampling.
    previous_rng = np.random.get_state()
    np.random.seed(seed)
    stream = PairStream(fit)
    batches = [stream.sample(CFG["training"]["effective_pairs"]) for _ in range(CFG["training"]["updates"])]
    np.random.set_state(previous_rng)
    seed_everything(seed)
    generator = Generator(data.candidates[fit[0]["candidate1"]])
    state = generator.state(data.candidates[fit[0]["candidate1"]])
    seed_everything(seed)
    adapter = generator.attach(condition["structure"], state)
    generator.effect = condition["effect"]
    optimizer = optimizer_for(adapter)
    run = ROOT / "runs" / name / str(seed)
    run.mkdir(parents=True, exist_ok=True)
    resume = run / "resume.pt"
    first_step, best = 0, float("inf")
    if resume.exists():
        checkpoint = torch.load(resume, map_location="cpu", weights_only=False)
        if checkpoint["identity"] != code_identity():
            raise RuntimeError("Resume protocol changed")
        adapter.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        restore_rng(checkpoint["rng"])
        first_step, best = checkpoint["step"], checkpoint["best"]
    started = time.monotonic()
    for index in range(first_step, CFG["training"]["updates"]):
        pairs, swaps = batches[index]
        values, _ = pair_update(generator, data, pairs, swaps, optimizer, seed * 10000000 + index * 100)
        step = index + 1
        event = dict(step=step, **values)
        if step in CFG["training"]["validation_updates"]:
            event["validation"] = validate(generator, data)
            value = event["validation"]["future_latent_MSE"]
            if value < best:
                best = value
                save_torch(run / "best.pt", dict(model=adapter.state_dict(), step=step, name=name, seed=seed,
                                                protocol_sha256=sha(PROTOCOL), identity=code_identity(),
                                                validation=event["validation"]))
        with (run / "train.jsonl").open("a") as log:
            log.write(json.dumps(event) + "\n")
        if step % 50 == 0 or step in CFG["training"]["validation_updates"]:
            save_torch(resume, dict(model=adapter.state_dict(), optimizer=optimizer.state_dict(), rng=rng_state(),
                                   step=step, best=best, protocol_sha256=sha(PROTOCOL), identity=code_identity()))
            record(f"runs/{name}/{seed}/status.json", dict(status="training", step=step, device=gpu,
                                                         seconds=time.monotonic()-started, last=event))
            print(json.dumps(dict(name=name, seed=seed, **event)), flush=True)
    save_torch(run / "final.pt", dict(model=adapter.state_dict(), step=step, name=name, seed=seed,
                                     protocol_sha256=sha(PROTOCOL), identity=code_identity()))
    record(f"runs/{name}/{seed}/status.json", dict(status="completed", step=step, device=gpu,
                                                 seconds=time.monotonic()-started, frozen=generator.check_frozen()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("preflight", "smoke", "train"))
    parser.add_argument("--name")
    parser.add_argument("--seed", type=int, default=195)
    args = parser.parse_args()
    torch.set_num_threads(4)
    if args.stage == "train":
        train(args.name, args.seed)
    else:
        {"preflight": preflight, "smoke": smoke}[args.stage]()
