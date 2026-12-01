"""Sealed-test evaluation, paired cluster uncertainty, and measured inference costs."""
from collections import defaultdict
import argparse
import copy
import json
from pathlib import Path
import subprocess
import time

import numpy as np
import torch

from common import sha
from consequence_data import ConsequenceData
from consequence_readouts import ConsequenceReadout, MAIN_NAMES, ACTION, SINGLE, DUAL, MATCHED
from consequence_storage import ROOT, dump
from consequence_train import gpu_entry

NATIVE = "released_Cosmos_native_discounted_value"
NAMES = (*MAIN_NAMES, ACTION)


def interval(values):
    valid = np.asarray(values)[np.isfinite(values)]
    return {"low": float(np.quantile(valid, .025)), "high": float(np.quantile(valid, .975)),
            "valid_replicates": len(valid)} if len(valid) else None


def divide(a, b):
    return np.divide(a, b, out=np.full_like(a, np.nan, dtype=np.float64), where=b != 0)


def group_sum(values, group, count):
    return np.bincount(group, weights=values, minlength=count)


def metrics(candidate_ids, pairs, logits, probabilities, preferences, candidates, groups, bootstrap):
    group_lookup = {g: i for i, g in enumerate(groups)}
    count = len(groups)
    weights = np.concatenate((np.ones((1, count)), bootstrap), 0)
    results = {}
    distributions = {}

    def record(name, values):
        point = values[0]
        results[name] = {"value": float(point) if np.isfinite(point) else None,
                         "cluster_CI95": interval(values[1:])}
        distributions[name] = values[1:]

    if candidate_ids:
        y = np.asarray([candidates[cid]["success"] for cid in candidate_ids], dtype=bool)
        s = np.asarray([probabilities[cid] for cid in candidate_ids])
        cg = np.asarray([group_lookup[candidates[cid]["association_group"]] for cid in candidate_ids])
        success_n = weights @ group_sum(y.astype(float), cg, count)
        failure_n = weights @ group_sum((~y).astype(float), cg, count)
        sm = divide(weights @ group_sum(s * y, cg, count), success_n)
        fm = divide(weights @ group_sum(s * (~y), cg, count), failure_n)
        record("success_mean", sm)
        record("failure_mean", fm)
        record("success_minus_failure_gap", sm - fm)
        record("failure_mean_as_optimism", fm)
        record("failure_score_at_least_half", divide(weights @ group_sum(((s >= .5) & ~y).astype(float), cg, count), failure_n))
        record("success_score_below_half", divide(weights @ group_sum(((s < .5) & y).astype(float), cg, count), success_n))
        _, inverse = np.unique(s, return_inverse=True)
        positive = np.zeros((count, inverse.max() + 1))
        negative = np.zeros_like(positive)
        np.add.at(positive, (cg, inverse), y.astype(float))
        np.add.at(negative, (cg, inverse), (~y).astype(float))
        wp, wn = weights @ positive, weights @ negative
        auc = divide((wp * (np.cumsum(wn, axis=1) - .5 * wn)).sum(1), wp.sum(1) * wn.sum(1))
        record("AUROC", auc)
    if pairs:
        pg = np.asarray([group_lookup[p["association_group"]] for p in pairs])
        y1 = np.asarray([candidates[p["candidate1"]]["success"] for p in pairs], dtype=float)
        y2 = np.asarray([candidates[p["candidate2"]]["success"] for p in pairs], dtype=float)
        d = np.asarray([preferences[p["pair_id"]] for p in pairs])
        mixed = y1 != y2
        correct = np.where(d == 0, .5, (np.sign(d) == np.sign(y1 - y2)).astype(float))
        independent = np.asarray([logits[p["candidate1"]] - logits[p["candidate2"]] for p in pairs])
        independent_correct = np.where(independent == 0, .5, (np.sign(independent) == np.sign(y1 - y2)).astype(float))
        mixed_n = weights @ group_sum(mixed.astype(float), pg, count)
        pair_n = weights @ group_sum(np.ones(len(pairs)), pg, count)
        record("mixed_accuracy", divide(weights @ group_sum(correct * mixed, pg, count), mixed_n))
        record("independent_value_mixed_accuracy", divide(weights @ group_sum(independent_correct * mixed, pg, count), mixed_n))
        record("selected_success_mixed", divide(weights @ group_sum(correct * mixed, pg, count), mixed_n))
        selected = np.where(d > 0, y1, np.where(d < 0, y2, (y1 + y2) / 2))
        record("selected_success_all", divide(weights @ group_sum(selected, pg, count), pair_n))
        record("success_success_coverage", divide(weights @ group_sum((y1 * y2), pg, count), pair_n))
        record("failure_failure_coverage", divide(weights @ group_sum((1 - y1) * (1 - y2), pg, count), pair_n))
        record("mixed_tie_fraction", divide(weights @ group_sum(((d == 0) & mixed).astype(float), pg, count), mixed_n))
    return {
        "unique_candidates": len(candidate_ids), "pairs": len(pairs),
        "candidate_groups": len({candidates[cid]["association_group"] for cid in candidate_ids}),
        "pair_groups": len({p["association_group"] for p in pairs}),
        "mixed_pairs": sum(p["outcome"] == "mixed" for p in pairs), "metrics": results,
    }, distributions


def strata(data, pairs, ids):
    yield "full", pairs, ids
    near = [p for p in pairs if p["near"]]
    near_ids = sorted({p[k] for p in near for k in ("candidate1", "candidate2")})
    yield "fixed_near", near, near_ids
    for task in sorted(data.tasks):
        yield "task/" + task, [p for p in pairs if p["task"] == task], [cid for cid in ids if data.candidates[cid]["task"] == task]
    families = {cid: sorted({o["family"] for o in data.candidates[cid]["occurrences"]}) for cid in ids}
    severities = {cid: sorted({o["severity"] for o in data.candidates[cid]["occurrences"]}) for cid in ids}
    for family in sorted({f for fs in families.values() for f in fs}):
        ps = [p for p in pairs if len(p["families1"]) == len(p["families2"]) == 1
              and (p["families1"] == [family] or p["families2"] == [family])]
        cs = [cid for cid in ids if families[cid] == [family]]
        yield "singleton_family/" + family, ps, cs
    for severity in sorted({s for ss in severities.values() for s in ss}):
        ps = [p for p in pairs if len(p["severities1"]) == len(p["severities2"]) == 1
              and (p["severities1"] == [severity] or p["severities2"] == [severity])]
        cs = [cid for cid in ids if severities[cid] == [severity]]
        yield "singleton_severity/" + str(severity), ps, cs
    for clipped in (False, True):
        ps = [p for p in pairs if any(data.candidates[p[k]]["clip_max"] > 0 for k in ("candidate1", "candidate2")) == clipped]
        cs = [cid for cid in ids if (data.candidates[cid]["clip_max"] > 0) == clipped]
        yield "clipped" if clipped else "unclipped", ps, cs
    strict = [p for p in pairs if len(p["families1"]) == len(p["families2"]) == 1
              and p["families1"] == p["families2"] and len(p["severities1"]) == len(p["severities2"]) == 1
              and p["severities1"] == p["severities2"]]
    yield "same_family_same_severity", strict, sorted({p[k] for p in strict for k in ("candidate1", "candidate2")})


@torch.inference_mode()
def predict(model, data, ids, pairs, action):
    logits = {}
    for start in range(0, len(ids), 16):
        batch = ids[start:start + 16]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            value = model.independent_value(*data.candidate_batch(batch, action))
        logits.update(zip(batch, value.float().cpu().tolist()))
    probability = {cid: float(torch.sigmoid(torch.tensor(logits[cid]))) for cid in ids}
    preferences = {}
    for start in range(0, len(pairs), 16):
        batch = pairs[start:start + 16]
        inputs, _ = data.batch(batch, action=action)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            d = model.joint_preference(*inputs)
        preferences.update(zip([p["pair_id"] for p in batch], d.float().cpu().tolist()))
    swap, equal = 0.0, 0.0
    checked = pairs[:64]
    for start in range(0, len(checked), 16):
        batch = checked[start:start + 16]
        (current, task, first, second), _ = data.batch(batch, action=action)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            reversed_d = model.joint_preference(current, task, second, first).float()
            identical_d = model.joint_preference(current, task, first, first).float()
        forward_d = torch.tensor([preferences[p["pair_id"]] for p in batch], device="cuda")
        swap = max(swap, float((forward_d + reversed_d).abs().max()))
        equal = max(equal, float(identical_d.abs().max()))
    if swap != 0 or equal != 0:
        raise RuntimeError("Evaluation swap/equal-input consistency failed")
    return logits, probability, preferences, {"swap_max_abs": swap, "identical_max_abs": equal,
                                            "checked_pairs": len(checked), "selection": "first_64_pair_IDs"}


@torch.inference_mode()
def latency(model, data, pair, action):
    (current, task, first, second), _ = data.batch([pair], action=action)

    def measurement(joint):
        for _ in range(5):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                if joint:
                    model(current, task, first, second)
                else:
                    model.independent_value(current, task, first)
                    model.independent_value(current, task, second)
        torch.cuda.synchronize()
        samples = []
        for _ in range(20):
            before, after = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            before.record()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                if joint:
                    model(current, task, first, second)
                else:
                    model.independent_value(current, task, first)
                    model.independent_value(current, task, second)
            after.record()
            torch.cuda.synchronize()
            samples.append(before.elapsed_time(after))
        return {"mean_ms": float(np.mean(samples)), "median_ms": float(np.median(samples)),
                "p95_ms": float(np.quantile(samples, .95)), "iterations": 20, "warmup": 5}

    return {"both_independent_values": measurement(False), "both_values_and_preference": measurement(True),
            "batch_pairs": 1, "resident_cached_features": True}


def load_model(data, pool, name, seed):
    directory = ROOT / "runs" / pool / name / str(seed)
    run = json.loads((directory / "run.json").read_text())
    if run["status"] != "passed" or run["step"] != data.protocol["training"]["steps"]:
        raise RuntimeError("Evaluation requires the fixed final checkpoint")
    if sha(directory / "checkpoint.pt") != run["checkpoint_sha256"]:
        raise RuntimeError("Final checkpoint content changed")
    state = torch.load(directory / "checkpoint.pt", map_location="cpu", weights_only=False)
    if (state["metadata"]["readout_code_sha256"] != sha("consequence_readouts.py")
            or state["metadata"]["protocol_sha256"] != sha("consequence_protocol.yaml")):
        raise RuntimeError("Evaluation code/protocol differs from trained model")
    model = ConsequenceReadout(name).cuda().eval()
    model.load_state_dict(state["model"])
    return model


@torch.inference_mode()
def end_to_end(data):
    from consequence_interface import load_runtime, read_hdf_observation
    from consequence_cache import generate
    from consequence_prepare import encode_rgb, frozen_runtime
    verified = json.loads((ROOT / "interface_validation.json").read_text())
    chosen = verified["pairs"][0]
    first = data.candidates[chosen["first"]["candidate_id"]]
    second = data.candidates[chosen["second"]["candidate_id"]]
    subprocess.run(["nvidia-smi"], check=True)
    load_started = time.monotonic()
    runtime = load_runtime(task=first["task"], language=first["language"])
    roots = frozen_runtime(runtime)
    load_seconds = time.monotonic() - load_started
    models = {name: load_model(data, "primary", name, 195) for name in MAIN_NAMES}
    rows = []
    for _ in range(3):
        torch.cuda.synchronize()
        started = time.monotonic()
        obs = read_hdf_observation(first["observation_path"], first["t"])
        base = runtime[4].get_action(
            runtime[0], runtime[1], runtime[3], obs, first["language"], seed=195,
            num_denoising_steps_action=5, generate_future_state_and_value_in_parallel=False)
        rgb1, _, _ = generate(runtime, base, first, native_value=False)
        rgb2, _, _ = generate(runtime, base, second, native_value=False)
        current_rgb = np.stack((obs["primary_image"], obs["wrist_image"]))
        features = []
        for rgb in (current_rgb, rgb1, rgb2):
            z = np.concatenate([encode_rgb(runtime, image[None]) for image in rgb])
            features.append(torch.from_numpy(z.transpose(0, 2, 3, 1).reshape(1, 2, 196, 16)).cuda())
        task = torch.tensor([data.tasks[first["task"]]], device="cuda")
        torch.cuda.synchronize()
        generation_encoding_seconds = time.monotonic() - started
        per_model = {}
        for name, model in models.items():
            torch.cuda.synchronize()
            readout_started = time.monotonic()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                model(features[0], task, features[1], features[2])
            torch.cuda.synchronize()
            head_seconds = time.monotonic() - readout_started
            per_model[name] = {"readout_wall_seconds": head_seconds,
                               "end_to_end_wall_seconds": generation_encoding_seconds + head_seconds}
        rows.append({"generation_and_all_six_camera_encodes_seconds": generation_encoding_seconds,
                     "models": per_model})
    if any(p.requires_grad or p.grad is not None for m in roots.values() for p in m.parameters()):
        raise RuntimeError("End-to-end benchmark must not train generator or encoder")
    return {"fixed_train_pair_id": chosen["pair_id"], "repeats": rows,
            "seed": 195, "shared_both_futures": True, "native_value_not_needed_for_new_heads": True,
            "generator_model_load_seconds_separate_from_steady_state": load_seconds,
            "CUDA_VISIBLE_DEVICES": __import__("os").environ["CUDA_VISIBLE_DEVICES"],
            "peak_allocated_bytes_with_generator": torch.cuda.max_memory_allocated()}


def main():
    device = gpu_entry()
    checks = json.loads((ROOT / "evaluation_checks.json").read_text())
    if checks["status"] != "passed" or checks["code_sha256"] != sha(Path(__file__)):
        raise RuntimeError("Metric verification must pass for this evaluation implementation")
    completion = json.loads((ROOT / "training_complete.json").read_text())
    if completion["status"] != "passed" or completion["training_sha256"] != sha(ROOT / "training.json"):
        raise RuntimeError("All preregistered primary and supported holdout runs must finish before evaluation")
    data = ConsequenceData().to("cuda")
    output = {"status": "running", "pools": {}, "aggregation": {}, "differences": {},
              "scope": "offline_executed_candidates_eval_development_only_test_sealed",
              "bootstrap": "2000_association_group_resamples_shared_across_models_and_seeds",
              "native_scale": "discounted_value_not_calibrated_success_probability",
              "family_pair_strata": "both_singleton_family_at_least_one_from_named_family",
              "severity_pair_strata": "both_singleton_severity_at_least_one_from_named_severity",
              "clipped_pair_stratum": "at_least_one_clipped_candidate",
              "candidate_strata": "candidate_own_family_severity_clipping_independent_of_partner"}
    bootstrap_results = defaultdict(dict)
    predictions_dir = ROOT / "evaluation_predictions"
    predictions_dir.mkdir(exist_ok=True)
    partitions = json.loads((ROOT / "readout_partitions.json").read_text())
    expected = {f"{pool}/{name}/{seed}"
                for pool in ("primary", "wrist_tilt_holdout")
                if partitions[pool]["status"] == "qualified"
                for name in NAMES for seed in data.protocol["training"]["seeds"]}
    training = json.loads((ROOT / "training.json").read_text())
    finished = {key for key, run in training.items() if run.get("status") == "passed"}
    if finished != expected or completion["runs"] != len(expected):
        raise RuntimeError("Completion record does not cover every preregistered model, pool and seed")
    for pool in ("primary", "wrist_tilt_holdout"):
        if partitions[pool]["status"] != "qualified":
            output["pools"][pool] = {"status": "not_executed_insufficient_support"}
            continue
        pairs = data.partition(pool, "eval")
        ids = sorted({p[key] for p in pairs for key in ("candidate1", "candidate2")})
        groups = sorted({p["association_group"] for p in pairs})
        bootstrap = np.random.default_rng(195).multinomial(len(groups), np.full(len(groups), 1 / len(groups)), size=2000)
        data.prepare_actions(data.partition(pool, "fit"))
        output["pools"][pool] = {}
        native = {cid: float(data.native_value[data.condition_rows[cid]]) for cid in ids}
        native_d = {p["pair_id"]: native[p["candidate1"]] - native[p["candidate2"]] for p in pairs}
        experiments = [(NATIVE, None)] + [(name, seed) for name in NAMES for seed in (195, 196, 197)]
        for name, seed in experiments:
            label = name if seed is None else f"{name}/{seed}"
            started = time.monotonic()
            if name == NATIVE:
                logits, probability, preferences = native, native, native_d
                consistency = {"swap_max_abs": 0.0, "identical_max_abs": 0.0, "basis": "scalar_difference"}
                timing = None
            else:
                model = load_model(data, pool, name, seed)
                logits, probability, preferences, consistency = predict(model, data, ids, pairs, name == ACTION)
                timing = latency(model, data, pairs[0], name == ACTION)
                del model
                torch.cuda.empty_cache()
            np.savez_compressed(
                predictions_dir / f"{pool}_{name}_{seed}.npz",
                candidate_ids=np.asarray(ids), pair_ids=np.asarray([p["pair_id"] for p in pairs]),
                logits=np.asarray([logits[cid] for cid in ids], dtype=np.float32),
                scores=np.asarray([probability[cid] for cid in ids], dtype=np.float32),
                preference=np.asarray([preferences[p["pair_id"]] for p in pairs], dtype=np.float32))
            entry = {"strata": {}, "consistency": consistency, "cached_feature_latency": timing}
            for key, ps, cs in strata(data, pairs, ids):
                result, draws = metrics(cs, ps, logits, probability, preferences, data.candidates, groups, bootstrap)
                entry["strata"][key] = result
                if key in ("full", "fixed_near"):
                    bootstrap_results[(pool, name, key)][seed] = draws
            entry["evaluation_seconds"] = time.monotonic() - started
            output["pools"][pool][label] = entry
            dump("evaluation_progress.json", output)
            print(json.dumps({"pool": pool, "model": name, "seed": seed,
                              "full": entry["strata"]["full"], "seconds": entry["evaluation_seconds"]}), flush=True)
    for (pool, name, subset), by_seed in bootstrap_results.items():
        if name == NATIVE:
            continue
        aggregation_key = f"{pool}/{name}/{subset}"
        output["aggregation"][aggregation_key] = {}
        for metric in by_seed[195]:
            points = [output["pools"][pool][f"{name}/{seed}"]["strata"][subset]["metrics"][metric]["value"]
                      for seed in (195, 196, 197)]
            if any(v is None for v in points):
                continue
            mean_draws = np.mean([by_seed[seed][metric] for seed in (195, 196, 197)], axis=0)
            output["aggregation"][aggregation_key][metric] = {
                "mean": float(np.mean(points)), "seed_std": float(np.std(points, ddof=1)),
                "cluster_CI95_of_three_seed_mean": interval(mean_draws), "seeds": points}
    for pool in ("primary", "wrist_tilt_holdout"):
        if partitions[pool]["status"] != "qualified":
            continue
        for subset in ("full", "fixed_near"):
            for a, b in ((DUAL, SINGLE), (MATCHED, DUAL), (MATCHED, SINGLE), (MATCHED, ACTION)):
                key = f"{pool}/{subset}/{a}_minus_{b}"
                output["differences"][key] = {}
                for metric in ("mixed_accuracy", "AUROC", "selected_success_all"):
                    a_entry = output["aggregation"][f"{pool}/{a}/{subset}"].get(metric)
                    b_entry = output["aggregation"][f"{pool}/{b}/{subset}"].get(metric)
                    if not a_entry or not b_entry:
                        continue
                    draws = np.mean([bootstrap_results[(pool, a, subset)][seed][metric]
                                     - bootstrap_results[(pool, b, subset)][seed][metric]
                                     for seed in (195, 196, 197)], axis=0)
                    output["differences"][key][metric] = {
                        "mean_difference": a_entry["mean"] - b_entry["mean"],
                        "paired_cluster_CI95": interval(draws)}
    matched_full = output["aggregation"][f"primary/{MATCHED}/full"]["mixed_accuracy"]
    dual_full = output["aggregation"][f"primary/{DUAL}/full"]["mixed_accuracy"]
    matched_near = output["aggregation"][f"primary/{MATCHED}/fixed_near"]["mixed_accuracy"]
    dual_near = output["aggregation"][f"primary/{DUAL}/fixed_near"]["mixed_accuracy"]
    trigger = (matched_full["mean"] > dual_full["mean"] and matched_near["mean"] > dual_near["mean"]
               and all(a > b for a, b in zip(matched_full["seeds"], dual_full["seeds"])))
    output["allowed_ablation_trigger"] = {"triggered": trigger, "rule": data.protocol["ablations"]["trigger"]}
    output["end_to_end_cost"] = end_to_end(data)
    output.update(status="passed", protocol_sha256=sha("consequence_protocol.yaml"),
                  readout_code_sha256=sha("consequence_readouts.py"), code_sha256=sha(Path(__file__)),
                  training_manifest_sha256=sha(ROOT / "training.json"), CUDA_VISIBLE_DEVICES=device,
                  torch_version=torch.__version__, test_opened=False)
    dump("evaluation.json", output)


def verify_metrics():
    from sklearn.metrics import roc_auc_score
    ids = [str(i) for i in range(6)]
    groups = ["a", "b", "c"]
    labels = np.asarray([1, 0, 1, 0, 1, 0])
    scores = np.asarray([.8, .2, .5, .5, .1, .9])
    candidates = {cid: {"success": bool(labels[i]), "association_group": groups[i // 2]}
                  for i, cid in enumerate(ids)}
    pairs = [{"pair_id": str(i), "candidate1": str(2 * i), "candidate2": str(2 * i + 1),
              "association_group": group, "outcome": "mixed"} for i, group in enumerate(groups)]
    counts = np.asarray([[1, 1, 1], [3, 0, 0], [0, 3, 0], [0, 0, 3], [2, 1, 0]])
    probability = dict(zip(ids, scores))
    preference = {str(i): scores[2 * i] - scores[2 * i + 1] for i in range(3)}
    points, draws = metrics(ids, pairs, probability, probability, preference, candidates, groups, counts)
    expected_auc = np.asarray([roc_auc_score(labels, scores, sample_weight=np.repeat(c, 2)) for c in counts])
    error = float(np.max(np.abs(draws["AUROC"] - expected_auc)))
    expected_correct = (counts @ np.asarray([1, .5, 0])) / counts.sum(1)
    if (error > 1e-12 or abs(points["metrics"]["AUROC"]["value"] - 3.5 / 9) > 1e-12
            or not np.array_equal(draws["mixed_accuracy"], expected_correct)
            or not np.array_equal(draws["selected_success_all"], expected_correct)):
        raise RuntimeError("Cluster weighting, AUROC tie treatment, or pair selection metric failed")
    dump("evaluation_checks.json", {"status": "passed", "synthetic_known_answer_only": True,
                                   "AUROC_matches_sklearn_sample_weight_max_abs": error,
                                   "tie_and_repeated_group_cases": len(counts),
                                   "code_sha256": sha(Path(__file__)), "test_opened": False})
    print("cluster metric known-answer and sklearn-weighted comparisons passed", flush=True)


if __name__ == "__main__":
    torch.set_num_threads(4)
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("verify", "evaluate"), default="evaluate", nargs="?")
    main() if parser.parse_args().stage == "evaluate" else verify_metrics()
