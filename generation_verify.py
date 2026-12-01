"""Bounded independent inference and main-interval acceptance checks."""
import argparse
import json
from pathlib import Path

import h5py
import numpy as np
import torch

from consequence_data import ConsequenceData
from consequence_train import gpu_entry
from generation_runtime import CFG, ROOT, Generator, record


def probe():
    gpu = gpu_entry()
    data = ConsequenceData(load_cache=False)
    fit = data.partition("primary", "fit")
    ids = [fit[0]["candidate1"], fit[0]["candidate2"]]
    generator = Generator(data.candidates[ids[0]])
    checks = []
    from cosmos_policy.models.policy_text2world_model import replace_latent_with_action_chunk
    with h5py.File(CFG["data"]["previous_root"] + "/shared_cache.h5", "r") as h:
        for cid in ids:
            candidate = data.candidates[cid]
            state = generator.state(candidate)
            action = generator.action(candidate)
            with torch.no_grad():
                injected = replace_latent_with_action_chunk(
                    state["latent"].clone(), action, state["batch"]["action_latent_idx"])
                official = generator.model.generate_samples_from_batch(
                    __import__("copy").deepcopy(state["batch"]), n_sample=1, num_steps=1,
                    seed=195, skip_vae_encoding=True, previous_generated_latent=injected,
                    use_variance_scale=False)
                ours = generator.generate(state, action)
                maximum = float((ours-official).abs().max())
                rgb = generator.rgb(state, ours)
            historical = h["future_rgb"][data.condition_rows[cid]]
            error = int(np.max(np.abs(rgb.astype(int)-historical.astype(int))))
            checks.append(dict(candidate_id=cid, official_latent_max_error=maximum,
                               historical_RGB_max_error=error, camera_order=["primary", "wrist"]))
            if maximum != 0 or error != 0:
                record("baseline_equivalence.json", dict(status="failed", checks=checks))
                raise RuntimeError("New independent sampler differs from audited official frozen baseline")
    record("baseline_equivalence.json", dict(status="passed", device=gpu, checks=checks,
                                             frozen=generator.check_frozen()))


def recompute():
    """Read manifests directly and bootstrap counts without project metrics."""
    training_audit()
    previous = ROOT.parent / "frozen_consequence_20261109"
    candidates = {c["candidate_id"]: c for c in map(json.loads, (previous/"candidates.jsonl").read_text().splitlines())}
    pairs = {p["pair_id"]: p for p in map(json.loads, (previous/"pairs.jsonl").read_text().splitlines())}
    evaluation = json.loads((ROOT/"evaluation.json").read_text())
    groups = sorted({p["association_group"] for p in pairs.values() if p["split"] == "eval"})
    draws = np.random.default_rng(195).multinomial(len(groups), np.ones(len(groups))/len(groups), size=2000)
    left, right = CFG["evaluation"]["main_comparison"]
    result = {}
    for tool in ("fixed", "matched"):
        condition_values = {}
        condition_draws = {}
        for name in (left, right):
            seed_values, seed_draws = [], []
            for generator_seed in (195, 196, 197):
                for readout_seed in (195, 196, 197):
                    file = ROOT/"scores"/tool/f"{name}_{generator_seed}_best_{readout_seed}.npz"
                    with np.load(file) as saved:
                        ps = [pairs[p] for p in saved["pair_ids"].tolist()]
                        preference = saved["preference"]
                    for subset in ("full", "fixed_near"):
                        successes, counts = np.zeros(len(groups)), np.zeros(len(groups))
                        lookup = {g: i for i, g in enumerate(groups)}
                        for pair, score in zip(ps, preference):
                            y1 = bool(candidates[pair["candidate1"]]["success"])
                            y2 = bool(candidates[pair["candidate2"]]["success"])
                            if y1 == y2 or (subset == "fixed_near" and not pair["near"]):
                                continue
                            group = lookup[pair["association_group"]]
                            counts[group] += 1
                            successes[group] += .5 if score == 0 else float((score > 0) == y1)
                        value = successes.sum()/counts.sum()
                        distribution = (draws @ successes)/(draws @ counts)
                        condition_values.setdefault((name, subset), []).append(value)
                        condition_draws.setdefault((name, subset), []).append(distribution)
            if len(condition_values[(name, "full")]) != 9:
                raise RuntimeError("Expected complete generator-by-readout 3x3 grid")
        for subset in ("full", "fixed_near"):
            mean = np.mean(condition_values[(left, subset)]) - np.mean(condition_values[(right, subset)])
            distribution = np.mean(condition_draws[(left, subset)], axis=0)-np.mean(condition_draws[(right, subset)], axis=0)
            ci = np.quantile(distribution, [.025, .975])
            reported = evaluation["differences"][f"{tool}/{left}_minus_{right}/best/{subset}/mixed_accuracy"]
            error = max(abs(mean-reported["mean"]), abs(ci[0]-reported["cluster_CI95"]["low"]),
                        abs(ci[1]-reported["cluster_CI95"]["high"]))
            if error > 1e-12:
                raise RuntimeError("Independent main comparison interval differs")
            result[f"{tool}/{subset}"] = dict(mean=float(mean), CI95=ci.tolist(), max_error=float(error))
    record("independent_main_recompute.json", dict(status="passed", comparisons=result,
                                                   training_rerun=False, bootstrap_replicates=2000))


def training_audit():
    from generation_models import FutureAdapter
    from common import sha
    previous = Path(CFG["data"]["previous_root"])
    preflight = json.loads((ROOT / "preflight.json").read_text())
    for name, digest in preflight["original_manifests"].items():
        if sha(previous / name) != digest:
            raise RuntimeError(f"Original data manifest changed: {name}")
    output = {}
    pending = []
    for condition in CFG["conditions"]:
        for seed in CFG["training"]["seeds"]:
            directory = ROOT / "runs" / condition["name"] / str(seed)
            if not (directory / "status.json").exists():
                pending.append(f"{condition['name']}/{seed}")
                continue
            status = json.loads((directory / "status.json").read_text())
            if status["status"] != "completed" or status["step"] != 2000:
                pending.append(f"{condition['name']}/{seed}")
                continue
            events = [json.loads(line) for line in (directory / "train.jsonl").read_text().splitlines()]
            if [e["step"] for e in events] != list(range(1, 2001)):
                raise RuntimeError("Training update log is missing or duplicates optimizer steps")
            validation = [e for e in events if "validation" in e]
            if [e["step"] for e in validation] != CFG["training"]["validation_updates"]:
                raise RuntimeError("Generator validation schedule differs")
            if any(e["validation"]["candidates"] != 616 or not e["validation"]["free_generation"] for e in validation):
                raise RuntimeError("Generator validation did not cover all free-generation candidates")
            best_step = min(validation, key=lambda e: (e["validation"]["future_latent_MSE"], e["step"]))["step"]
            torch.manual_seed(seed)
            initial = torch.nn.Module()
            initial.layers = torch.nn.ModuleList([
                FutureAdapter(2048, 64, condition["structure"]) for _ in range(2)])
            initial_state = initial.state_dict()
            best = torch.load(directory / "best.pt", map_location="cpu", weights_only=False)
            final = torch.load(directory / "final.pt", map_location="cpu", weights_only=False)
            resume = torch.load(directory / "resume.pt", map_location="cpu", weights_only=False)
            if best["step"] != best_step or final["step"] != 2000 or resume["step"] != 2000:
                raise RuntimeError("Saved checkpoint step or best selection differs")
            updated = [key for key in initial_state if not torch.equal(initial_state[key], final["model"][key])]
            if len(updated) != len(initial_state):
                raise RuntimeError("Some trainable generator tensors did not update")
            optimizer_steps = [int(value["step"]) for value in resume["optimizer"]["state"].values()]
            if not optimizer_steps or set(optimizer_steps) != {2000}:
                raise RuntimeError("Generator optimizer states do not substantiate 2000 updates")
            if any(not torch.equal(final["model"][key], resume["model"][key]) for key in final["model"]):
                raise RuntimeError("Final generator weights differ from terminal recovery state")
            if not status["frozen"]["parameters_unchanged"] or not status["frozen"]["gradients_absent"]:
                raise RuntimeError("Frozen model integrity check failed")
            output[f"{condition['name']}/{seed}"] = dict(
                step=2000, best_step=best_step, updated_tensors=len(updated), tensors=len(initial_state),
                validation_candidates=616, optimizer_parameter_states=len(optimizer_steps),
                best_sha256=sha(directory / "best.pt"), final_sha256=sha(directory / "final.pt"),
                freeze_evidence="runtime_parameter_versions_and_gradients_from_training_log_not_full_backbone_retraining")
            del initial, initial_state, best, final, resume
    record("training_acceptance.json", dict(status="passed" if not pending else "partial",
                                            completed_runs=len(output), pending_runs=pending,
                                            runs=output, original_manifests_unchanged=True,
                                            formal_test_opened=False, training_rerun=False))


def evaluation_probe():
    device = gpu_entry()
    from evidence_cache import load_encoder, encode
    from generation_evaluate import encode_fixed
    from generation_infer import load_adapter
    data = ConsequenceData(load_cache=False)
    pair = data.partition("primary", "fit")[0]
    candidate = data.candidates[pair["candidate1"]]
    generator = Generator(candidate)
    state = generator.state(candidate)
    checkpoint = ROOT / "runs/ordinary_action_base/195/best.pt"
    saved = load_adapter(generator, state, checkpoint)
    encoder, transform = load_encoder()
    with torch.no_grad():
        latent = generator.generate(state, generator.action(candidate))
        rgb = generator.rgb(state, latent)
        features = encode_fixed(encoder, transform, rgb)
        # Match the historical encoder on an audited fit image.
        with h5py.File(CFG["data"]["previous_root"] + "/shared_cache.h5", "r") as h:
            current = h["current_rgb"][data.current_rows[candidate["state_id"]]]
        encoded = encode_fixed(encoder, transform, current)
        historical = np.load(Path(CFG["data"]["evidence_root"]) / "current.npy", mmap_mode="r")
        error = float(np.max(np.abs(encoded-historical[data.current_rows[candidate["state_id"]]])))
        repeated = generator.rgb(state, generator.generate(state, generator.action(candidate)))
    if error != 0 or not np.array_equal(rgb, repeated):
        raise RuntimeError("Evaluation encoder cache or mixed generation/encoding reproducibility differs")
    record("evaluation_fit_probe.json", dict(status="passed", device=device, fit_candidate=candidate["candidate_id"],
                                             checkpoint_step=saved["step"], DINO_historical_max_error=error,
                                             features_shape=list(features.shape), repeated_RGB_exact=True,
                                             frozen=generator.check_frozen(), eval_used=False))


def loss_gradient_probe():
    device = gpu_entry()
    from generation_train import pair_update
    from consequence_train import seed_everything
    data = ConsequenceData(load_cache=False)
    pair = data.partition("primary", "fit")[0]
    candidate = data.candidates[pair["candidate1"]]
    generator = Generator(candidate)
    state = generator.state(candidate)
    result = {}
    for structure in ("ordinary", "difference"):
        seed_everything(195)
        adapter = generator.attach(structure, state)
        optimizer = torch.optim.AdamW(adapter.parameters(), lr=0, weight_decay=0, foreach=False)
        snapshots, losses = [], []
        for effect in (False, True):
            generator.effect = effect
            values, _ = pair_update(generator, data, [pair], [False], optimizer, 195)
            # pair_update clips before optimizer.step. Recover the original
            # gradient vector, with the same factor used by clip_grad_norm_.
            factor = max(1., values["gradient_norm"] + 1e-6)
            snapshots.append(torch.cat([p.grad.detach().float().flatten() * factor
                                        for p in adapter.parameters()]).cpu())
            losses.append(values)
        base, total = snapshots
        weighted_effect = total-base
        result[structure] = dict(
            base_loss=losses[0]["base"], effect_loss=losses[1]["effect"],
            effect_weight=CFG["training"]["effect_weight"],
            base_gradient_norm=float(base.norm()), weighted_effect_gradient_norm=float(weighted_effect.norm()),
            unweighted_effect_gradient_norm=float(weighted_effect.norm())/CFG["training"]["effect_weight"],
            finite=bool(torch.isfinite(total).all()), weights_unchanged_lr_zero=True)
        if not result[structure]["finite"] or result[structure]["weighted_effect_gradient_norm"] == 0:
            raise RuntimeError("Intervention supervision has zero or nonfinite parameter gradients")
    record("loss_gradient_scale.json", dict(status="passed", device=device, fit_pair=pair["pair_id"],
                                            results=result, eval_used=False, frozen=generator.check_frozen()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("probe", "recompute", "evaluation_probe", "loss_gradient_probe", "training_audit"))
    args = parser.parse_args()
    torch.set_num_threads(4)
    {"probe": probe, "recompute": recompute, "evaluation_probe": evaluation_probe,
     "loss_gradient_probe": loss_gradient_probe, "training_audit": training_audit}[args.stage]()
