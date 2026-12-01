"""New modality separation only; no Cosmos inference and no formal test access."""
import json
from pathlib import Path
import sys
import time

import h5py
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from common import LEGACY, STORE, allowed_queries, dump, log, read_jsonl, sha
from data import language_vectors
from metrics import auc, report

SEEDS = (195, 196, 197)


def pool(array, slots):
    if array.shape != (1, 16, 3, 28, 28):
        raise ValueError("Unexpected cache layout: " + str(array.shape))
    return array[0, :, slots].astype(np.float32).mean((-1, -2)).reshape(-1)


def fit(x, y, rows):
    train = np.asarray([i for i, r in enumerate(rows) if r["split"] == "train"])
    tasks = sorted({r["task"] for r in rows})
    folds = {}
    for task in tasks:
        keys = sorted({r["source_demo_id"] for r in rows if r["task"] == task and r["split"] == "train"})
        folds.update({(task, key): i % 3 for i, key in enumerate(keys)})
    all_scores = []
    for c in (.001, .01, .1, 1., 10., 100.):
        values = []
        for f in range(3):
            a = np.asarray([i for i in train if folds[(rows[i]["task"], rows[i]["source_demo_id"])] != f])
            b = np.asarray([i for i in train if folds[(rows[i]["task"], rows[i]["source_demo_id"])] == f])
            model = make_pipeline(StandardScaler(), LogisticRegression(
                C=c, solver="liblinear", max_iter=2000, random_state=195))
            model.fit(x[a], y[a])
            values.append(auc(y[b], model.predict_proba(x[b])[:, 1]))
        all_scores.append((float(np.mean(values)), c, values))
    _, c, _ = max(all_scores, key=lambda r: (r[0], -r[1]))
    model = make_pipeline(StandardScaler(), LogisticRegression(
        C=c, solver="liblinear", max_iter=2000, random_state=195))
    model.fit(x[train], y[train])
    evaluate = np.asarray([i for i, r in enumerate(rows) if r["split"] == "eval"])
    return model.predict_proba(x[evaluate])[:, 1], {
        "selected_C": c, "inner_train_source_cv": all_scores, "parameters": x.shape[1] + 1}


def main():
    started = time.monotonic()
    manifest = json.loads((STORE / "manifest.json").read_text())
    queries = manifest["queries"]
    job_map = {job: i for i, q in enumerate(queries) for job in q["job_ids"]}
    latest = {}
    # Only metadata is parsed here. Artifact files are opened after split and job filters.
    for r in read_jsonl(LEGACY / "outputs/diagnosis_full/jobs.jsonl"):
        if (r.get("job_id") in job_map and r.get("experiment") == "E0_E1"
                and r.get("split") in ("train", "eval", "evaluation")
                and r.get("status") == "success" and r.get("seed") in SEEDS):
            latest[(r["job_id"], r["seed"])] = r
    language, _ = language_vectors()
    features = {k: [] for k in ("base", "actions", "visual", "proprio", "real_visual")}
    rows, excluded, artifacts = [], [], {}
    for q in queries:
        job = sorted(q["job_ids"])[0]
        if any((job, seed) not in latest for seed in SEEDS):
            excluded.append({"job": job, "reason": "incomplete seed set"})
            continue
        values = []
        for seed in SEEDS:
            r = latest[(job, seed)]
            p = Path(r["artifact"])
            if sha(p) != r["artifact_sha256"]:
                raise RuntimeError("Cache checksum mismatch")
            with np.load(p, allow_pickle=False) as z:
                values.append({
                    "current_visual": pool(z["current"], slice(1, 3)),
                    "actions": z["actions"].astype(np.float32).reshape(-1),
                    "visual": pool(z["predicted"], slice(1, 3)),
                    "proprio": pool(z["predicted"], slice(0, 1)),
                    "real_visual": pool(z["real"], slice(1, 3)),
                })
            artifacts[str(p)] = r["artifact_sha256"]
        avg = {key: np.mean([v[key] for v in values], 0) for key in values[0]}
        with h5py.File(q["observation_path"], "r") as h:
            proprio = h["proprio"][q["t"]].astype(np.float32)
        features["base"].append(np.concatenate([avg["current_visual"], proprio, language[q["language"]]]))
        for key in ("actions", "visual", "proprio", "real_visual"):
            features[key].append(avg[key])
        rows.append(q)
    f = {k: np.asarray(v) for k, v in features.items()}
    bank = {
        "O": f["base"], "D": np.concatenate([f["base"], f["actions"]], 1),
        "O_predRGBLatent": np.concatenate([f["base"], f["visual"]], 1),
        "O_futureProprio": np.concatenate([f["base"], f["proprio"]], 1),
        "H": np.concatenate([f["base"], f["actions"], f["visual"]], 1),
        "O_realRGBLatent": np.concatenate([f["base"], f["real_visual"]], 1),
    }
    dump(STORE / "e1_inputs.json", {"artifacts": artifacts, "excluded": excluded,
                                   "dimensions": {k: v.shape[1] for k, v in bank.items()}})
    y = np.asarray([r["failure"] for r in rows])
    ev = [r for r in rows if r["split"] == "eval"]
    scores, fits = {}, {}
    with threadpool_limits(2):
        for name, x in bank.items():
            scores[name], fits[name] = fit(x, y, rows)
            log("E1_fit", group=name, parameters=fits[name]["parameters"])
        result = report(ev, scores, {
            "H-D": ("H", "D"), "visual-O": ("O_predRGBLatent", "O"),
            "real-predicted": ("O_realRGBLatent", "O_predRGBLatent")})
    result.update(
        fits=fits, excluded=excluded, seed_average=list(SEEDS),
        representation="VAE latent spatial global mean, excluding future proprio from visual groups; NOT decoded RGB",
        current_proprio="actual current proprio (9 dimensions), train-scaled",
        task="fixed cached T5 sequence mean, 1024 dimensions",
        success_dedup="one row per source/time/action/real trajectory; all pair mappings retained",
        seconds=time.monotonic() - started, manifest_sha256=sha(STORE / "manifest.json"))
    dump(STORE / "e1.json", result)
    np.savez_compressed(STORE / "e1_scores.npz", **scores)
    log("E1_complete", seconds=result["seconds"], groups=result["groups"])


if __name__ == "__main__":
    main()
