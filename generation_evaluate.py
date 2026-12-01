"""Decode RGB, use fixed/matched ordinary readouts, and compare paired seeds."""
import argparse
from collections import defaultdict
import copy
import gc
import json
from pathlib import Path
import time

import h5py
import numpy as np
import torch

from common import sha
from consequence_data import ConsequenceData, PairStream
from consequence_evaluate import predict, metrics, interval
from consequence_train import gpu_entry, seed_everything
from evidence_cache import load_encoder, encode, real_rgb
from evidence_data import EvidenceData
from evidence_evaluate import selected_strata, independent_points
from evidence_models import EvidenceReadout
from evidence_train import update, validate, optimizer_for
from generation_infer import load_adapter
from generation_runtime import CFG, ROOT, Generator, record, save_torch

EVIDENCE = Path(CFG["data"]["evidence_root"])
PREVIOUS = Path(CFG["data"]["previous_root"])
SEEDS = CFG["training"]["seeds"]
BASELINE = "frozen_Cosmos"


def encode_fixed(encoder, transform, rgb):
    # Match the audited DINO cache's float32 numerics while retaining the
    # official Cosmos backend flags around generation.
    cudnn_tf32 = torch.backends.cudnn.allow_tf32
    matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        return encode(encoder, transform, rgb)
    finally:
        torch.backends.cudnn.allow_tf32 = cudnn_tf32
        torch.backends.cuda.matmul.allow_tf32 = matmul_tf32


def output_directory(name, seed, pick):
    return ROOT / "predictions" / name / str(seed) / pick


def rebuild_features(path, rows):
    encoder, transform = load_encoder()
    features = np.lib.format.open_memmap(path / "features.npy", mode="w+", dtype="float32",
                                         shape=(rows, 2, 257, 384))
    with h5py.File(path / "rgb_latent.h5", "r") as h:
        for row in np.flatnonzero(h["done"][:]):
            features[row] = encode_fixed(encoder, transform, h["rgb"][row])
    features.flush()
    del encoder, features
    gc.collect()
    torch.cuda.empty_cache()


class OutputData(EvidenceData):
    def __init__(self, name, seed, pick="best"):
        ConsequenceData.__init__(self, load_cache=False)
        self.device = "cuda"
        self.current = torch.from_numpy(np.load(EVIDENCE / "current.npy", mmap_mode="c"))
        if name == BASELINE:
            self.future = torch.from_numpy(np.load(EVIDENCE / "predicted.npy", mmap_mode="c"))
        else:
            path = output_directory(name, seed, pick)
            complete = json.loads((path / "complete.json").read_text())
            if complete["status"] != "passed":
                raise RuntimeError("Generated RGB/feature cache is incomplete")
            self.future = torch.from_numpy(np.load(path / "features.npy", mmap_mode="c"))
            self.condition_rows = self.candidate_rows


def save_scores(model, data, path):
    pairs = data.partition("primary", "eval")
    ids = sorted({p[k] for p in pairs for k in ("candidate1", "candidate2")})
    logits, probabilities, preferences, constraints = predict(model, data, ids, pairs, False)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, candidate_ids=ids, pair_ids=[p["pair_id"] for p in pairs],
                        logits=[logits[c] for c in ids], scores=[probabilities[c] for c in ids],
                        preference=[preferences[p["pair_id"]] for p in pairs])
    return constraints


@torch.no_grad()
def reload_score_probe(model, data, path):
    with np.load(path) as saved:
        ids = saved["candidate_ids"][:16].tolist()
        pair_ids = saved["pair_ids"][:16].tolist()
        lookup = {p["pair_id"]: p for p in data.partition("primary", "eval")}
        pairs = [lookup[pid] for pid in pair_ids]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            values = model.independent_value(*data.candidate_batch(ids)).float().cpu().numpy()
            preferences = model.joint_preference(*data.batch(pairs)[0]).float().cpu().numpy()
        if not np.array_equal(values, saved["logits"][:16]) or not np.array_equal(preferences, saved["preference"][:16]):
            raise RuntimeError("Reloaded readout differs from persisted scores")
    return dict(candidates=16, pairs=16, maximum_error=0)


@torch.no_grad()
def generate_outputs(name, seed, pick):
    path = output_directory(name, seed, pick)
    if (path / "complete.json").exists():
        if not (path / "features.npy").exists():
            rebuild_features(path, len(ConsequenceData(load_cache=False).index["candidate_ids"]))
        return
    data = ConsequenceData(load_cache=False)
    ids = data.index["candidate_ids"]
    pairs = data.partition("primary", "eval")
    wanted = ids if pick == "best" else sorted({p[k] for p in pairs for k in ("candidate1", "candidate2")})
    wanted = sorted(wanted, key=lambda c: (data.candidates[c]["state_id"], c))
    candidate = data.candidates[wanted[0]]
    generator = Generator(candidate)
    state = generator.state(candidate)
    checkpoint = ROOT / "runs" / name / str(seed) / f"{pick}.pt"
    saved = load_adapter(generator, state, checkpoint)
    encoder, transform = load_encoder()
    path.mkdir(parents=True, exist_ok=True)
    feature_path = path / "features.npy"
    if feature_path.exists():
        features = np.lib.format.open_memmap(feature_path, mode="r+")
    else:
        features = np.lib.format.open_memmap(feature_path, mode="w+", dtype="float32",
                                             shape=(len(ids), 2, 257, 384))
    started = time.monotonic()
    with h5py.File(path / "rgb_latent.h5", "a") as h:
        if "rgb" not in h:
            h.create_dataset("rgb", (len(ids), 2, 224, 224, 3), dtype="uint8",
                             chunks=(1, 2, 224, 224, 3), compression="gzip", compression_opts=1)
            h.create_dataset("latent", (len(ids), 16, 2, 28, 28), dtype="float16",
                             chunks=(1, 16, 2, 28, 28), compression="gzip", compression_opts=1)
            h.create_dataset("done", (len(ids),), dtype=bool)
            h.attrs["checkpoint_sha256"] = sha(checkpoint)
        if h.attrs["checkpoint_sha256"] != sha(checkpoint):
            raise RuntimeError("Output cache checkpoint differs")
        for count, cid in enumerate(wanted, 1):
            row = data.candidate_rows[cid]
            if h["done"][row]:
                continue
            candidate = data.candidates[cid]
            state = generator.state(candidate)
            latent = generator.generate(state, generator.action(candidate))
            rgb = generator.rgb(state, latent)
            generator.target(candidate, state)
            features[row] = encode_fixed(encoder, transform, rgb)
            h["rgb"][row] = rgb
            h["latent"][row] = latent[:, :, generator.slots(state)][0].cpu().numpy()
            features.flush()
            h.flush()
            h["done"][row] = True
            if count % 100 == 0 or count == len(wanted):
                h.flush()
                record(str(path.relative_to(ROOT) / "progress.json"),
                       dict(completed=int(h["done"][:].sum()), requested=len(wanted),
                            seconds=time.monotonic()-started, checkpoint_step=saved["step"]))
                print(json.dumps(dict(name=name, seed=seed, pick=pick, generated=count, total=len(wanted))), flush=True)
        if not all(h["done"][data.candidate_rows[c]] for c in wanted):
            raise RuntimeError("Missing requested generated candidate")
        # Reload the adapter weights and regenerate one requested candidate.
        probe = wanted[0]
        state = generator.state(data.candidates[probe])
        load_adapter(generator, state, checkpoint)
        rgb = generator.rgb(state, generator.generate(state, generator.action(data.candidates[probe])))
        if not np.array_equal(rgb, h["rgb"][data.candidate_rows[probe]]):
            raise RuntimeError("Reloaded generator does not reproduce saved RGB")
    generator.check_frozen()
    record(str(path.relative_to(ROOT) / "complete.json"),
           dict(status="passed", candidates=len(wanted), checkpoint_sha256=sha(checkpoint),
                checkpoint_step=saved["step"], RGB_reloaded_probe=probe,
                reloaded_RGB_exact=True, seconds=time.monotonic()-started))
    generator.adapters.close()
    del generator, encoder, features
    gc.collect()
    torch.cuda.empty_cache()


def fixed_scores(name, seed, pick):
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    if all((ROOT / "scores" / "fixed" / f"{name}_{seed}_{pick}_{s}.npz").exists() for s in SEEDS):
        return
    data = OutputData(name, seed, pick)
    for readout_seed in SEEDS:
        path = ROOT / "scores" / "fixed" / f"{name}_{seed}_{pick}_{readout_seed}.npz"
        if path.exists():
            continue
        checkpoint = EVIDENCE / "runs" / "dino_real_dual" / str(readout_seed) / "best.pt"
        saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
        model = EvidenceReadout("dino_real_dual").cuda().eval()
        model.load_state_dict(saved["model"])
        checks = save_scores(model, data, path)
        model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=False)["model"])
        reload = reload_score_probe(model, data, path)
        record(str(path.relative_to(ROOT).with_suffix(".json")),
               dict(frozen_readout_sha256=sha(checkpoint), constraints=checks, reload=reload))
        del model
    del data
    gc.collect()
    torch.cuda.empty_cache()


def matched_scores(name, seed):
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    if all((ROOT / "scores" / "matched" / f"{name}_{seed}_best_{s}.npz").exists() for s in SEEDS):
        return
    data = OutputData(name, seed)
    fit = data.partition("primary", "fit")
    validation = data.partition("primary", "validation")
    for readout_seed in SEEDS:
        run = ROOT / "readouts" / name / str(seed) / str(readout_seed)
        path = ROOT / "scores" / "matched" / f"{name}_{seed}_best_{readout_seed}.npz"
        if path.exists():
            continue
        run.mkdir(parents=True, exist_ok=True)
        seed_everything(readout_seed)
        model = EvidenceReadout("dino_dual").cuda()
        optimizer = optimizer_for(model)
        # PairStream's own random sequence is materialized before updates.
        stream = PairStream(fit)
        batches = [stream.sample(16) for _ in range(CFG["readout"]["updates"])]
        first, best, best_step = 0, float("inf"), None
        if (run / "resume.pt").exists():
            saved = torch.load(run / "resume.pt", map_location="cpu", weights_only=False)
            model.load_state_dict(saved["model"])
            optimizer.load_state_dict(saved["optimizer"])
            first, best, best_step = saved["step"], saved["best"], saved["best_step"]
        started = time.monotonic()
        for index in range(first, CFG["readout"]["updates"]):
            pairs, swaps = batches[index]
            values = update(model, optimizer, data, pairs, swaps)
            step = index + 1
            event = dict(step=step, **values)
            if step in CFG["readout"]["validation_updates"]:
                event["validation"] = validate(model, data, validation)
                if event["validation"]["loss"] < best:
                    best, best_step = event["validation"]["loss"], step
                    save_torch(run / "best.pt", dict(model=model.state_dict(), step=step,
                                                    validation=event["validation"]))
            with (run / "train.jsonl").open("a") as log:
                log.write(json.dumps(event) + "\n")
            if step % 100 == 0 or step in CFG["readout"]["validation_updates"]:
                save_torch(run / "resume.pt", dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                                                  step=step, best=best, best_step=best_step))
        model.load_state_dict(torch.load(run / "best.pt", map_location="cpu", weights_only=False)["model"])
        model.eval()
        constraints = save_scores(model, data, path)
        model.load_state_dict(torch.load(run / "best.pt", map_location="cpu", weights_only=False)["model"])
        reload = reload_score_probe(model, data, path)
        record(str((run / "run.json").relative_to(ROOT)), dict(
            status="completed", step=step, best_step=best_step, best_validation=best,
            seconds=time.monotonic()-started, scorer_seed=readout_seed, constraints=constraints, reload=reload))
        del model, optimizer
        torch.cuda.empty_cache()
    del data
    gc.collect()


def mechanism(name, seed, pick):
    data = ConsequenceData(load_cache=False)
    pairs = data.partition("primary", "eval")
    ids = sorted({p[k] for p in pairs for k in ("candidate1", "candidate2")})
    real_features = np.load(EVIDENCE / "real.npy", mmap_mode="r")
    if name == BASELINE:
        features = np.load(EVIDENCE / "predicted.npy", mmap_mode="r")
        storage = PREVIOUS / "shared_cache.h5"
        row_for = data.condition_rows
        rgb_key = "future_rgb"
    else:
        storage = output_directory(name, seed, pick) / "rgb_latent.h5"
        features = np.load(output_directory(name, seed, pick) / "features.npy", mmap_mode="r")
        row_for = data.candidate_rows
        rgb_key = "rgb"
    pixel_error, feature_error, pair_error, direction, pixel_pair_error = [], [], [], [], []
    latent_pair_error, latent_error = [], []
    true_latents = {}
    real_images = {}
    with h5py.File(storage, "r") as h:
        for cid in ids:
            truth = real_rgb(data.candidates[cid]).astype(np.float32) / 255.
            prediction = h[rgb_key][row_for[cid]].astype(np.float32) / 255.
            real_images[cid] = truth
            pixel_error.append(float(np.abs(prediction-truth).mean()))
            feature_error.append(float(np.mean((features[row_for[cid], :, 1:] -
                                                  real_features[data.candidate_rows[cid], :, 1:]) ** 2)))
            if name != BASELINE:
                target = torch.load(ROOT / "targets" / (cid + ".pt"), map_location="cpu", weights_only=True)[0].numpy()
                true_latents[cid] = target
                latent_error.append(float(np.mean((h["latent"][row_for[cid]].astype(float) - target) ** 2)))
        for pair in pairs:
            left, right = pair["candidate1"], pair["candidate2"]
            delta_true = (real_features[data.candidate_rows[right], :, 1:] -
                          real_features[data.candidate_rows[left], :, 1:]).astype(np.float64)
            delta_pred = (features[row_for[right], :, 1:] - features[row_for[left], :, 1:]).astype(np.float64)
            pair_error.append(float(np.mean((delta_pred-delta_true) ** 2)))
            norm = float(np.linalg.norm(delta_true))
            direction.append(float(np.sum(delta_pred * delta_true) /
                                   max(norm * np.linalg.norm(delta_pred), 1e-8)) if norm > 1e-8 else np.nan)
            pred_difference = (h[rgb_key][row_for[right]].astype(np.float32) -
                               h[rgb_key][row_for[left]].astype(np.float32)) / 255.
            true_difference = real_images[right] - real_images[left]
            pixel_pair_error.append(float(np.mean((pred_difference-true_difference) ** 2)))
            if name != BASELINE:
                predicted_delta = (h["latent"][row_for[right]].astype(float) -
                                   h["latent"][row_for[left]].astype(float))
                latent_pair_error.append(float(np.mean(
                    (predicted_delta - (true_latents[right]-true_latents[left])) ** 2)))
    labels = np.asarray([data.candidates[c]["success"] for c in ids], dtype=bool)
    candidate_lookup = {cid: index for index, cid in enumerate(ids)}
    pair_lookup = {pair["pair_id"]: index for index, pair in enumerate(pairs)}
    strata_output = {}
    for subset, selected_pairs, selected_ids in selected_strata(data, pairs, ids):
        candidate_indices = [candidate_lookup[cid] for cid in selected_ids]
        pair_indices = [pair_lookup[pair["pair_id"]] for pair in selected_pairs]
        candidate_labels = labels[candidate_indices]
        rgb_errors = np.asarray(pixel_error)[candidate_indices]
        directions = np.asarray(direction)[pair_indices]
        strata_output[subset] = dict(
            candidates=len(candidate_indices), pairs=len(pair_indices),
            RGB_L1=float(rgb_errors.mean()) if len(rgb_errors) else None,
            success_RGB_L1=float(rgb_errors[candidate_labels].mean()) if candidate_labels.any() else None,
            failure_RGB_L1=float(rgb_errors[~candidate_labels].mean()) if (~candidate_labels).any() else None,
            DINO_spatial_pair_MSE=float(np.asarray(pair_error)[pair_indices].mean()) if pair_indices else None,
            RGB_pair_MSE=float(np.asarray(pixel_pair_error)[pair_indices].mean()) if pair_indices else None,
            direction_valid=int(np.isfinite(directions).sum()),
            DINO_direction_mean=float(np.nanmean(directions)) if np.isfinite(directions).any() else None)
    output = ROOT / "mechanism" / f"{name}_{seed}_{pick}.npz"
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, candidate_ids=ids, pair_ids=[p["pair_id"] for p in pairs],
                        RGB_L1=pixel_error, DINO_MSE=feature_error, DINO_pair_MSE=pair_error,
                        DINO_direction=direction, RGB_pair_MSE=pixel_pair_error,
                        latent_MSE=latent_error, latent_pair_MSE=latent_pair_error)
    record(str(output.relative_to(ROOT).with_suffix(".json")), dict(
        RGB_L1=float(np.mean(pixel_error)),
        success_RGB_L1=float(np.mean(np.asarray(pixel_error)[labels])),
        failure_RGB_L1=float(np.mean(np.asarray(pixel_error)[~labels])),
        DINO_spatial_pair_MSE=float(np.mean(pair_error)),
        DINO_direction_mean=float(np.nanmean(direction)), direction_valid=int(np.isfinite(direction).sum()),
        RGB_pair_MSE=float(np.mean(pixel_pair_error)),
        latent_pair_MSE=float(np.mean(latent_pair_error)) if latent_pair_error else None,
        strata=strata_output))


def score_dict(path):
    with np.load(path) as saved:
        return (saved["candidate_ids"].tolist(), dict(zip(saved["candidate_ids"], saved["logits"])),
                dict(zip(saved["candidate_ids"], saved["scores"])),
                dict(zip(saved["pair_ids"], saved["preference"])))


def statistics():
    from threadpoolctl import threadpool_limits
    threadpool_limits(limits=4)
    data = ConsequenceData(load_cache=False)
    pairs = data.partition("primary", "eval")
    ids = sorted({p[k] for p in pairs for k in ("candidate1", "candidate2")})
    groups = sorted({p["association_group"] for p in pairs})
    boots = np.random.default_rng(195).multinomial(len(groups), np.full(len(groups), 1/len(groups)), size=2000)
    output = dict(entries={}, means={}, differences={}, formal_test_opened=False)
    expected = {"fixed": set(), "matched": set()}
    for tool in expected:
        picks = ("best", "final") if tool == "fixed" else ("best",)
        for pick in picks:
            for scorer in SEEDS:
                expected[tool].add(f"{BASELINE}_195_{pick}_{scorer}")
                for condition in CFG["conditions"]:
                    for seed in SEEDS:
                        expected[tool].add(f"{condition['name']}_{seed}_{pick}_{scorer}")
        actual = {p.stem for p in (ROOT / "scores" / tool).glob("*.npz")}
        if actual != expected[tool]:
            raise RuntimeError(f"Incomplete {tool} score grid, missing={sorted(expected[tool]-actual)}, extra={sorted(actual-expected[tool])}")
    output["score_grid_counts"] = {tool: len(values) for tool, values in expected.items()}
    draws = defaultdict(list)
    points = defaultdict(list)
    checked, maximum = 0, 0.
    for tool in ("fixed", "matched"):
        for file in sorted((ROOT / "scores" / tool).glob("*.npz")):
            identity = file.stem.rsplit("_", 3)
            name, generator_seed, pick, scorer_seed = identity
            cs, logits, probabilities, preferences = score_dict(file)
            if cs != ids:
                raise RuntimeError("Score candidate whitelist changed")
            result = {}
            for subset, ps, subset_ids in selected_strata(data, pairs, ids):
                point, distribution = metrics(subset_ids, ps, logits, probabilities, preferences,
                                               data.candidates, groups, boots)
                independently = independent_points(subset_ids, ps, logits, probabilities, preferences, data)
                for metric, value in independently.items():
                    expected = point["metrics"][metric]["value"]
                    if value is not None:
                        maximum = max(maximum, abs(value-expected))
                        checked += 1
                result[subset] = point
                for metric in ("AUROC", "mixed_accuracy", "independent_value_mixed_accuracy"):
                    key = (tool, name, pick, subset, metric)
                    points[key].append(dict(generator_seed=int(generator_seed), scorer_seed=int(scorer_seed),
                                            value=point["metrics"][metric]["value"]))
                    draws[key].append(distribution[metric])
            output["entries"][f"{tool}/{file.stem}"] = result
    for key, values in points.items():
        if any(v["value"] is None for v in values):
            continue
        output["means"]["/".join(key)] = dict(
            mean=float(np.mean([v["value"] for v in values])), seed_grid=values,
            generator_seed_means={str(seed): float(np.mean([
                v["value"] for v in values if v["generator_seed"] == seed]))
                for seed in sorted({v["generator_seed"] for v in values})},
            scorer_seed_means={str(seed): float(np.mean([
                v["value"] for v in values if v["scorer_seed"] == seed])) for seed in SEEDS},
            cluster_CI95=interval(np.mean(draws[key], axis=0)))
    comparisons = [
        ("reference_consequence_base_effect", "ordinary_action_base_effect"),
        ("reference_consequence_base", "ordinary_action_base"),
        ("ordinary_action_base_effect", "ordinary_action_base"),
        ("reference_consequence_base_effect", "reference_consequence_base"),
        ("ordinary_action_base", BASELINE)]
    for tool in ("fixed", "matched"):
        for pick in ("best", "final"):
            for left, right in comparisons:
                for subset, _, _ in selected_strata(data, pairs, ids):
                    for metric in ("AUROC", "mixed_accuracy", "independent_value_mixed_accuracy"):
                        a, b = (tool, left, pick, subset, metric), (tool, right, pick, subset, metric)
                        if a not in draws or b not in draws:
                            continue
                        # Baseline has three scorer seeds and one generator identity.
                        difference = np.mean(draws[a], axis=0) - np.mean(draws[b], axis=0)
                        output["differences"]["/".join((tool, left+"_minus_"+right, pick, subset, metric))] = dict(
                            mean=output["means"]["/".join(a)]["mean"] - output["means"]["/".join(b)]["mean"],
                            cluster_CI95=interval(difference))
    if maximum > 1e-12:
        raise RuntimeError("Independent saved-score point metrics differ")
    output["independent_point_recompute"] = dict(checked=checked, maximum_absolute_error=maximum)
    mechanism_draws = {}
    for file in sorted((ROOT / "mechanism").glob("*.npz")):
        name, generator_seed, pick = file.stem.rsplit("_", 2)
        with np.load(file) as saved:
            values = saved["DINO_pair_MSE"]
            if saved["pair_ids"].tolist() != [p["pair_id"] for p in pairs]:
                raise RuntimeError("Mechanism pair whitelist changed")
            sums = np.asarray([sum(v for p, v in zip(pairs, values) if p["association_group"] == g) for g in groups])
            counts = np.asarray([sum(p["association_group"] == g for p in pairs) for g in groups])
            distribution = (boots @ sums) / (boots @ counts)
            mechanism_draws.setdefault((name, pick), []).append(distribution)
    output["mechanism_main"] = {}
    for (name, pick), distributions in mechanism_draws.items():
        paths = sorted((ROOT / "mechanism").glob(f"{name}_*_{pick}.json"))
        values = [json.loads(p.read_text())["DINO_spatial_pair_MSE"] for p in paths]
        output["mechanism_main"][f"{name}/{pick}"] = dict(
            mean=float(np.mean(values)), seed_values=values, cluster_CI95=interval(np.mean(distributions, axis=0)))
    output["mechanism_differences"] = {}
    for left_name, right_name in comparisons:
        for pick in ("best", "final"):
            left_key, right_key = (left_name, pick), (right_name, pick)
            if left_key in mechanism_draws and right_key in mechanism_draws:
                delta = (np.mean(mechanism_draws[left_key], axis=0)
                         - np.mean(mechanism_draws[right_key], axis=0))
                output["mechanism_differences"][f"{left_name}_minus_{right_name}/{pick}"] = dict(
                    mean=(output["mechanism_main"][f"{left_name}/{pick}"]["mean"]
                          - output["mechanism_main"][f"{right_name}/{pick}"]["mean"]),
                    cluster_CI95=interval(delta), lower_is_better=True)
    left, right = CFG["evaluation"]["main_comparison"]
    gain = output["differences"][f"fixed/{left}_minus_{right}/best/full/mixed_accuracy"]
    near = output["differences"][f"fixed/{left}_minus_{right}/best/fixed_near/mixed_accuracy"]
    a = output["means"][f"fixed/{left}/best/full/mixed_accuracy"]["seed_grid"]
    b = output["means"][f"fixed/{right}/best/full/mixed_accuracy"]["seed_grid"]
    seed_differences = {s: float(np.mean([v["value"] for v in a if v["generator_seed"] == s]) -
                                np.mean([v["value"] for v in b if v["generator_seed"] == s])) for s in SEEDS}
    matched = output["differences"][f"matched/{left}_minus_{right}/best/full/mixed_accuracy"]
    gates = dict(
        full_gain_at_least_two_points=gain["mean"] >= .02,
        full_CI_lower_positive=gain["cluster_CI95"]["low"] > 0,
        at_least_two_seeds_positive=sum(v > 0 for v in seed_differences.values()) >= 2,
        fixed_near_nonnegative=near["mean"] >= 0,
        DINO_pair_error_decreases=(output["mechanism_main"][f"{left}/best"]["mean"] <
                                   output["mechanism_main"][f"{right}/best"]["mean"]),
        no_reliable_matched_reversal=matched["cluster_CI95"]["high"] >= 0)
    output["closed_loop_gate"] = dict(triggered=all(gates.values()), checks=gates,
                                      generator_seed_differences=seed_differences)
    record("closed_loop_status.json", dict(
        status="required_gate_triggered_not_yet_executed" if all(gates.values()) else "not_executed_gate_not_triggered",
        gate=output["closed_loop_gate"], episodes=0))
    output["status"] = "passed"
    historical = json.loads((PREVIOUS / "evaluation.json").read_text())
    output["historical_references"] = dict(
        native=historical["pools"]["primary"]["released_Cosmos_native_discounted_value"],
        action_readouts={str(seed): historical["pools"]["primary"][
            f"current_dual_action_transformer/{seed}"] for seed in SEEDS},
        source_sha256=sha(PREVIOUS / "evaluation.json"),
        input_difference="Action readout uses fit z-scored executed actions, Cosmos uses clipped minmax actions")
    record("evaluation.json", output)


def all_stages():
    # Baseline outputs and official DINO features were independently audited.
    fixed_scores(BASELINE, 195, "best")
    fixed_scores(BASELINE, 195, "final")
    matched_scores(BASELINE, 195)
    mechanism(BASELINE, 195, "best")
    for condition in CFG["conditions"]:
        for seed in SEEDS:
            name = condition["name"]
            for pick in ("best", "final"):
                generate_outputs(name, seed, pick)
                fixed_scores(name, seed, pick)
                mechanism(name, seed, pick)
                if pick == "best":
                    matched_scores(name, seed)
                # This stage's large DINO cache can be reproduced from retained
                # compressed RGB after scoring and mechanism calculation.
                path = output_directory(name, seed, pick) / "features.npy"
                if path.exists():
                    path.unlink()
    statistics()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("all", "statistics"))
    args = parser.parse_args()
    torch.set_num_threads(4)
    if args.stage == "statistics":
        statistics()
    else:
        gpu_entry()
        all_stages()
