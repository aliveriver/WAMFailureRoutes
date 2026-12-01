"""Independent saved-score evaluation with the audited association-group bootstrap."""
import argparse
from collections import defaultdict
import json
import subprocess
import time

import numpy as np
import torch

from common import sha
from consequence_data import ConsequenceData
from consequence_evaluate import metrics, strata, predict, latency, interval, NATIVE
from consequence_storage import ROOT as PREVIOUS
from consequence_train import gpu_entry
from evidence_data import CFG, ROOT, EvidenceData, record
from evidence_models import EvidenceReadout, NAMES


def score_path(name, seed, pick):
    return ROOT / "scores" / f"{name}_{seed}_{pick}.npz"


def load_model(name, seed, pick):
    directory = ROOT / "runs" / name / str(seed)
    run = json.loads((directory / "run.json").read_text())
    if run["status"] != "passed" or run["step"] != 8000:
        raise RuntimeError("All training steps must finish before eval")
    filename = "best" if pick == "best" else "latest"
    path = directory / f"{filename}.pt"
    if sha(path) != run[f"{filename}_sha256"]:
        raise RuntimeError("Saved model hash changed")
    saved = torch.load(path, map_location="cpu", weights_only=False)
    for filename, digest in saved["identity"]["hashes"].items():
        if sha(filename) != digest:
            raise RuntimeError("Model code/protocol changed after training")
    model = EvidenceReadout(name).cuda().eval()
    model.load_state_dict(saved["model"])
    return model, run, saved["step"]


@torch.inference_mode()
def reloaded_probe(name, seed, pick, data, saved):
    model, _, _ = load_model(name, seed, pick)
    ids = saved["candidate_ids"][:32].tolist()
    pairs = data.partition("primary", "eval")[:48]
    logits = {}
    preference = {}
    for start in range(0, len(ids), 16):
        batch = ids[start:start + 16]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            output = model.independent_value(*data.candidate_batch(batch))
        logits.update(zip(batch, output.float().cpu().tolist()))
    for start in range(0, len(pairs), 16):
        batch = pairs[start:start + 16]
        inputs, _ = data.batch(batch)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            output = model.joint_preference(*inputs)
        preference.update(zip([p["pair_id"] for p in batch], output.float().cpu().tolist()))
    if not np.array_equal(saved["logits"][:32], [logits[cid] for cid in ids]):
        raise RuntimeError("Reloaded candidate inference differs from saved scores")
    if not np.array_equal(saved["preference"][:48], [preference[p["pair_id"]] for p in pairs]):
        raise RuntimeError("Reloaded joint inference differs from saved scores")
    return dict(candidates=32, pairs=48, max_abs_error=0., equality="bitwise")


def predictions():
    gpu_entry()
    if not (ROOT / "training_complete.json").exists():
        raise RuntimeError("Finish all 15 runs before evaluating")
    (ROOT / "scores").mkdir(exist_ok=True)
    evidence = {}
    for name in NAMES:
        data = EvidenceData(name, "cuda")
        pairs = data.partition("primary", "eval")
        ids = sorted({p[k] for p in pairs for k in ("candidate1", "candidate2")})
        for seed in CFG["training"]["seeds"]:
            for pick in ("best", "endpoint"):
                subprocess.run(["nvidia-smi"], check=True)
                path = score_path(name, seed, pick)
                model, run, step = load_model(name, seed, pick)
                started = time.monotonic()
                logits, probabilities, preferences, consistency = predict(model, data, ids, pairs, False)
                timing = latency(model, data, pairs[0], False)
                np.savez_compressed(path, candidate_ids=np.asarray(ids),
                                    pair_ids=np.asarray([p["pair_id"] for p in pairs]),
                                    logits=np.asarray([logits[cid] for cid in ids], dtype=np.float32),
                                    scores=np.asarray([probabilities[cid] for cid in ids], dtype=np.float32),
                                    preference=np.asarray([preferences[p["pair_id"]] for p in pairs], dtype=np.float32))
                del model
                torch.cuda.empty_cache()
                with np.load(path) as saved:
                    probe = reloaded_probe(name, seed, pick, data, saved)
                entry = dict(step=step, parameters=run["parameters"], train_seconds=run["seconds"],
                             latency=timing, consistency=consistency, reload=probe,
                             scores_sha256=sha(path), inference_seconds=time.monotonic() - started)
                evidence[f"{name}/{seed}/{pick}"] = entry
                record("scores_progress.json", evidence)
                print(json.dumps(dict(model=name, seed=seed, pick=pick, **entry)), flush=True)
                torch.cuda.empty_cache()
        del data
    record("scores_complete.json", dict(status="passed", entries=evidence, formal_runs=15, checkpoint_outputs=30,
                                       evaluation_code_sha256=sha(__file__)))


def score_dict(path):
    with np.load(path) as saved:
        ids = saved["candidate_ids"].tolist()
        return (ids, dict(zip(ids, saved["logits"].astype(float))),
                dict(zip(ids, saved["scores"].astype(float))),
                dict(zip(saved["pair_ids"].tolist(), saved["preference"].astype(float))))


def selected_strata(data, pairs, ids):
    for key, ps, cs in strata(data, pairs, ids):
        if key in ("full", "fixed_near", "clipped", "unclipped") or key.startswith("task/"):
            yield key, ps, cs


def independent_points(ids, pairs, logits, scores, preferences, data):
    from sklearn.metrics import roc_auc_score
    labels = [data.candidates[cid]["success"] for cid in ids]
    auc = float(roc_auc_score(labels, [scores[cid] for cid in ids])) if len(set(labels)) == 2 else None
    mixed = [p for p in pairs if p["outcome"] == "mixed"]
    correct = []
    independent_correct = []
    for pair in mixed:
        d = preferences[pair["pair_id"]]
        value_difference = logits[pair["candidate1"]] - logits[pair["candidate2"]]
        sign = data.candidates[pair["candidate1"]]["success"] - data.candidates[pair["candidate2"]]["success"]
        correct.append(.5 if d == 0 else float((d > 0) == (sign > 0)))
        independent_correct.append(.5 if value_difference == 0 else float((value_difference > 0) == (sign > 0)))
    return dict(AUROC=auc, mixed_accuracy=float(np.mean(correct)) if correct else None,
                independent_value_mixed_accuracy=float(np.mean(independent_correct)) if independent_correct else None)


def statistics():
    from threadpoolctl import threadpool_limits
    threadpool_limits(limits=4)
    data = ConsequenceData(load_cache=False)
    pairs = data.partition("primary", "eval")
    ids = sorted({p[k] for p in pairs for k in ("candidate1", "candidate2")})
    groups = sorted({p["association_group"] for p in pairs})
    boots = np.random.default_rng(195).multinomial(len(groups), np.full(len(groups), 1 / len(groups)), size=2000)
    output = dict(status="running", entries={}, aggregation={}, differences={},
                  bootstrap=dict(unit="association_group", replicates=2000, seed=195, shared_draws=True),
                  formal_test_opened=False, candidate_AUROC_unit="unique_candidate",
                  ties="half", native_scale="historical_discounted_value_not_binary_probability")
    draws_by_model = defaultdict(dict)
    max_error, checked = 0., 0
    entries = [(name, seed, pick) for pick in ("best", "endpoint") for name in NAMES for seed in (195, 196, 197)]
    for name, seed, pick in entries:
        path = score_path(name, seed, pick)
        cs, logits, scores, preferences = score_dict(path)
        if cs != ids:
            raise RuntimeError("Saved evaluation candidate whitelist differs")
        with np.load(path) as stored:
            if stored["pair_ids"].tolist() != [p["pair_id"] for p in pairs]:
                raise RuntimeError("Saved pair whitelist differs")
        result = {}
        for subset, ps, cs in selected_strata(data, pairs, ids):
            point, draws = metrics(cs, ps, logits, scores, preferences, data.candidates, groups, boots)
            independently = independent_points(cs, ps, logits, scores, preferences, data)
            for key, value in independently.items():
                other = point["metrics"][key]["value"]
                if (value is None) != (other is None):
                    raise RuntimeError("Independent metric null mismatch")
                if value is not None:
                    max_error = max(max_error, abs(value - other))
                    checked += 1
            result[subset] = point
            draws_by_model[(pick, name, subset)][seed] = draws
        output["entries"][f"{name}/{seed}/{pick}"] = result
        print(json.dumps(dict(statistics=name, seed=seed, pick=pick)), flush=True)
    # The historical native score is loaded from the exact same shared Cosmos cache.
    import h5py
    with h5py.File(PREVIOUS / "shared_cache.h5", "r") as h:
        native = h["native_value"][:]
    scores = {cid: float(native[data.condition_rows[cid]]) for cid in ids}
    preference = {p["pair_id"]: scores[p["candidate1"]] - scores[p["candidate2"]] for p in pairs}
    output["native"] = {}
    for subset, ps, cs in selected_strata(data, pairs, ids):
        output["native"][subset] = metrics(cs, ps, scores, scores, preference, data.candidates, groups, boots)[0]
    for (pick, name, subset), by_seed in draws_by_model.items():
        aggregate = {}
        for metric in by_seed[195]:
            points = [output["entries"][f"{name}/{seed}/{pick}"][subset]["metrics"][metric]["value"] for seed in (195, 196, 197)]
            if any(value is None for value in points):
                continue
            aggregate[metric] = dict(mean=float(np.mean(points)), seed_SD=float(np.std(points, ddof=1)),
                                     seed_values=points, cluster_CI95=interval(np.mean([by_seed[s][metric] for s in (195, 196, 197)], 0)))
        output["aggregation"][f"{pick}/{name}/{subset}"] = aggregate
    for pick in ("best", "endpoint"):
        for left, right in CFG["evaluation"]["comparisons"]:
            for subset, _, _ in selected_strata(data, pairs, ids):
                key = f"{pick}/{left}_minus_{right}/{subset}"
                output["differences"][key] = {}
                for metric in ("AUROC", "mixed_accuracy", "independent_value_mixed_accuracy"):
                    a = output["aggregation"][f"{pick}/{left}/{subset}"].get(metric)
                    b = output["aggregation"][f"{pick}/{right}/{subset}"].get(metric)
                    if a is None or b is None:
                        continue
                    delta = np.mean([draws_by_model[(pick, left, subset)][s][metric]
                                     - draws_by_model[(pick, right, subset)][s][metric] for s in (195, 196, 197)], axis=0)
                    output["differences"][key][metric] = dict(mean=a["mean"] - b["mean"], cluster_CI95=interval(delta))
    if max_error > 1e-12:
        raise RuntimeError(f"Independent saved-score metrics differ: {max_error}")
    output.update(status="passed", saved_score_recompute=dict(checked=checked, max_abs_error=max_error),
                  strict_same_family_same_severity_pairs=sum(
                      len(p["families1"]) == len(p["families2"]) == 1 and p["families1"] == p["families2"]
                      and len(p["severities1"]) == len(p["severities2"]) == 1 and p["severities1"] == p["severities2"] for p in pairs))
    record("evaluation.json", output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("predict", "statistics"))
    torch.set_num_threads(4)
    {"predict": predictions, "statistics": statistics}[parser.parse_args().stage]()
