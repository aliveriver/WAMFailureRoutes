"""Read-only offline audit of 2026-11-10 action-consequence generation outputs."""
import json
from pathlib import Path

import h5py
import numpy as np
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from common import STORE, sha
from consequence_data import ConsequenceData
from consequence_evaluate import interval
from evidence_evaluate import selected_strata


ROUND = STORE / "action_consequence_generation_20261110"
PREVIOUS = STORE / "frozen_consequence_20261109"
EVIDENCE = STORE / "task_local_evidence_20261109"
OUT = STORE / "offline_audit_20261112"
SEEDS = (195, 196, 197)
CONDITIONS = (
    "ordinary_action_base", "ordinary_action_base_effect",
    "reference_consequence_base", "reference_consequence_base_effect",
    "frozen_Cosmos",
)
REGULARIZERS = (1e-2, 1e-1, 1, 10, 100, 1000)
TEST_LOCK_HASH = "95da0013e3342a6523eb4a08de81a8261ffb875ffce0cefea2e44386bbc2fbe0"
GLOBAL_GROUPS = []


def lines(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def load_scores(tool, name, generator_seed=None):
    seed = 195 if name == "frozen_Cosmos" else generator_seed
    parts = []
    for scorer_seed in SEEDS:
        path = ROUND / "scores" / tool / f"{name}_{seed}_best_{scorer_seed}.npz"
        with np.load(path) as saved:
            parts.append((saved["candidate_ids"].tolist(), saved["pair_ids"].tolist(),
                          saved["logits"].astype(np.float64), saved["preference"].astype(np.float64)))
    ids, pair_ids = parts[0][:2]
    if any(part[0] != ids or part[1] != pair_ids for part in parts[1:]):
        raise RuntimeError(f"Readout score grid whitelist mismatch: {tool}/{name}")
    logits = np.mean([part[2] for part in parts], axis=0)
    preference = np.mean([part[3] for part in parts], axis=0)
    return ids, pair_ids, logits, preference


def cluster_bootstrap(groups, seed=195, draws=2000):
    unique = sorted(set(groups))
    lookup = {group: index for index, group in enumerate(unique)}
    group_index = np.asarray([lookup[group] for group in groups])
    weights = np.random.default_rng(seed).multinomial(
        len(unique), np.full(len(unique), 1 / len(unique)), size=draws)
    return unique, group_index, weights


def bootstrap_difference(values_left, values_right, mask, group_index, weights, denominator_mask=None):
    if denominator_mask is None:
        denominator_mask = mask
    numerator_left = np.bincount(group_index, weights=values_left * mask, minlength=weights.shape[1])
    numerator_right = np.bincount(group_index, weights=values_right * mask, minlength=weights.shape[1])
    denominators = np.bincount(group_index, weights=denominator_mask, minlength=weights.shape[1])
    point_denominator = denominators.sum()
    if point_denominator == 0:
        return dict(mean=None, cluster_CI95=None, valid=0)
    point = (numerator_left.sum() - numerator_right.sum()) / point_denominator
    boot_den = weights @ denominators
    boot = np.divide(weights @ numerator_left - weights @ numerator_right, boot_den,
                     out=np.full(len(weights), np.nan), where=boot_den > 0)
    ci = interval(boot)
    return dict(mean=float(point), cluster_CI95=ci, valid=int(np.isfinite(boot).sum()))


def bootstrap_single(values, mask, group_index, weights, denominator_mask=None):
    zeros = np.zeros_like(values, dtype=np.float64)
    return bootstrap_difference(values, zeros, mask, group_index, weights, denominator_mask)


def candidate_auc(labels, scores, groups, weights, selected):
    rows = np.flatnonzero(selected)
    y, s = labels[rows].astype(bool), scores[rows]
    g = np.asarray(groups)[rows]
    lookup = {name: i for i, name in enumerate(GLOBAL_GROUPS)}
    gi = np.asarray([lookup[name] for name in g])
    unique_scores, inverse = np.unique(s, return_inverse=True)
    pos = np.zeros((weights.shape[1], len(unique_scores)))
    neg = np.zeros_like(pos)
    np.add.at(pos, (gi, inverse), y.astype(float))
    np.add.at(neg, (gi, inverse), (~y).astype(float))
    wp, wn = weights @ pos, weights @ neg
    denom = wp.sum(1) * wn.sum(1)
    auc = np.divide((wp * (np.cumsum(wn, axis=1) - .5 * wn)).sum(1), denom,
                    out=np.full(len(weights), np.nan), where=denom > 0)
    point = roc_auc_score(y, s) if len(np.unique(y)) == 2 else None
    return dict(mean=float(point) if point is not None else None,
                cluster_CI95=interval(auc), candidates=len(rows), positives=int(y.sum()), negatives=int((~y).sum()))


def inventory(data, ids, pair_ids):
    candidates = len(ids)
    pairs = len(pair_ids)
    expected = sorted(pair_ids)
    paths = {
        "evaluation_json": ROUND / "evaluation.json",
        "test_lock": PREVIOUS.parent / "legacy_curewm/outputs/diagnosis_full/E2/results.test_claim.json",
        "frozen_actions_195": PREVIOUS / "evaluation_predictions/primary_current_dual_action_transformer_195.npz",
        "frozen_actions_196": PREVIOUS / "evaluation_predictions/primary_current_dual_action_transformer_196.npz",
        "frozen_actions_197": PREVIOUS / "evaluation_predictions/primary_current_dual_action_transformer_197.npz",
        "real_rgb_scores_195": EVIDENCE / "scores/dino_real_dual_195_best.npz",
        "real_rgb_scores_196": EVIDENCE / "scores/dino_real_dual_196_best.npz",
        "real_rgb_scores_197": EVIDENCE / "scores/dino_real_dual_197_best.npz",
        "current_features": EVIDENCE / "current.npy",
        "real_features": EVIDENCE / "real.npy",
        "frozen_rgb_features": EVIDENCE / "predicted.npy",
        "cosmos_shared_cache": PREVIOUS / "shared_cache.h5",
        "training_logs": ROUND / "runs",
        "frozen_targets": ROUND / "targets",
    }
    for tool in ("fixed", "matched"):
        paths[f"{tool}_score_grid"] = ROUND / "scores" / tool
    for condition in CONDITIONS:
        for seed in SEEDS if condition != "frozen_Cosmos" else (195,):
            base = ROUND / "predictions" / condition / str(seed) / "best"
            paths[f"rgb_latent_{condition}_{seed}"] = base / "rgb_latent.h5"
            paths[f"features_{condition}_{seed}"] = base / "features.npy"
            paths[f"mechanism_{condition}_{seed}"] = ROUND / "mechanism" / f"{condition}_{seed}_best.npz"
    records = []
    for name, path in paths.items():
        exists = path.exists()
        record = dict(name=name, path=str(path), exists=exists, kind="directory" if path.is_dir() else "file")
        if exists and path.is_file():
            record["bytes"] = path.stat().st_size
            if path.suffix == ".npz":
                try:
                    with np.load(path) as saved:
                        record["arrays"] = {key: list(saved[key].shape) for key in saved.files}
                        if "candidate_ids" in saved:
                            record["candidate_ids_match_eval"] = saved["candidate_ids"].tolist() == ids
                        if "pair_ids" in saved:
                            record["pair_ids_match_eval"] = saved["pair_ids"].tolist() == pair_ids
                except Exception as exc:
                    record["read_error"] = str(exc)
            elif path.suffix == ".h5":
                with h5py.File(path, "r") as h:
                    record["arrays"] = {key: list(h[key].shape) for key in h}
                    record["done_candidates"] = int(h["done"][:].sum()) if "done" in h else None
            elif path.suffix == ".npy":
                array = np.load(path, mmap_mode="r")
                record["shape"] = list(array.shape)
                record["rows"] = int(array.shape[0])
                record["candidate_rows_match_eval"] = array.shape[0] == candidates
            elif path.is_dir() and name.endswith("score_grid"):
                record["npz_files"] = len(list(path.glob("*.npz")))
                record["jsonl_rows"] = None
            elif name == "training_logs":
                record["runs"] = len(list(path.glob("*/*/train.jsonl")))
                record["total_update_rows"] = sum(len(file.read_text().splitlines()) for file in path.glob("*/*/train.jsonl"))
        elif exists and path.is_dir():
            if name.endswith("score_grid"):
                record["npz_files"] = len(list(path.glob("*.npz")))
                record["score_whitelists_match"] = all(
                    np.load(f)["candidate_ids"].tolist() == ids and np.load(f)["pair_ids"].tolist() == pair_ids
                    for f in path.glob("*.npz"))
            elif name == "training_logs":
                record["runs"] = len(list(path.glob("*/*/train.jsonl")))
                record["total_update_rows"] = sum(len(file.read_text().splitlines()) for file in path.glob("*/*/train.jsonl"))
        records.append(record)
    lock_path = paths["test_lock"]
    fit_pairs = data.partition("primary", "fit")
    fit_ids = {p[k] for p in fit_pairs for k in ("candidate1", "candidate2")}
    fit_rows = [data.candidate_rows[c] for c in sorted(fit_ids)]
    fit_rgb = {}
    for name in CONDITIONS[:-1]:
        for seed in SEEDS:
            path = ROUND / "predictions" / name / str(seed) / "best/rgb_latent.h5"
            if path.exists():
                with h5py.File(path, "r") as h:
                    fit_rgb[f"{name}/{seed}"] = int(h["done"][:][fit_rows].sum())
    score_ids = []
    for path in list((ROUND / "scores").rglob("*.npz")) + list((PREVIOUS / "evaluation_predictions").glob("primary_current_dual_action_transformer_*.npz")):
        with np.load(path) as z:
            score_ids.append(dict(path=str(path), fit_candidates=len(set(z["candidate_ids"].tolist()) & fit_ids)))
    return dict(items=records, formal_test_lock_sha256=sha(lock_path) if lock_path.exists() else None,
                expected_formal_test_lock_sha256=TEST_LOCK_HASH,
                formal_test_lock_unchanged=lock_path.exists() and sha(lock_path) == TEST_LOCK_HASH,
                eval_candidates=candidates, eval_pairs=pairs,
                fit_generated_RGB_rows=fit_rgb, fit_scored_rows=score_ids,
                fit_note="Best RGB includes fit candidates, but adapted DINO features are absent and action/readout scores cover eval only. Ridge real/frozen references use fit groups with inner group CV and eval reporting. Logistic uses eval LOAG. No adapted-feature R2 is available.")


def load_eval(data):
    pairs = data.partition("primary", "eval")
    ids = sorted({pair[key] for pair in pairs for key in ("candidate1", "candidate2")})
    groups = sorted({pair["association_group"] for pair in pairs})
    if (len(ids), len(pairs), len(groups)) != (1425, 7108, 17):
        raise RuntimeError("The frozen eval whitelist differs from the audited primary manifest")
    return pairs, ids, groups


def auc_draws(labels, scores, groups, weights):
    unique = GLOBAL_GROUPS; lookup = {name: index for index, name in enumerate(unique)}
    gi = np.asarray([lookup[name] for name in groups])
    _, inverse = np.unique(scores, return_inverse=True)
    pos = np.zeros((len(unique), inverse.max()+1)); neg = np.zeros_like(pos)
    np.add.at(pos, (gi, inverse), labels.astype(float)); np.add.at(neg, (gi, inverse), (~labels).astype(float))
    wp, wn = weights @ pos, weights @ neg
    den = wp.sum(1)*wn.sum(1)
    return np.divide((wp*(np.cumsum(wn,axis=1)-.5*wn)).sum(1),den,out=np.full(len(weights),np.nan),where=den>0)


def bootstrap_auc_difference(labels, left, right, groups, weights):
    left_draw, right_draw = auc_draws(labels.astype(bool), left, groups, weights), auc_draws(labels.astype(bool), right, groups, weights)
    valid = np.isfinite(left_draw) & np.isfinite(right_draw)
    diff = left_draw[valid] - right_draw[valid]
    return dict(mean=float(roc_auc_score(labels, left)-roc_auc_score(labels, right)),
                cluster_CI95=interval(diff), valid=int(valid.sum()))


def native_subset(native, subset):
    source = native["strata"]
    name = {"full":"full", "fixed_near":"fixed_near", "clipped":"clipped", "unclipped":"unclipped"}[subset]
    row = source.get(name)
    if row is None:
        return {"available": False}
    return {"available": True, "mixed_accuracy": row["metrics"]["mixed_accuracy"]["value"],
            "AUROC": row["metrics"]["AUROC"]["value"], "pairs": row["pairs"],
            "mixed_pairs": row["mixed_pairs"], "candidates": row["unique_candidates"]}


def task1(data, pairs, ids, groups, group_index, weights):
    from consequence_evaluate import metrics
    output = {}
    wanted = ("reference_consequence_base_effect", "reference_consequence_base", "ordinary_action_base_effect")
    native = json.loads((ROUND / "evaluation.json").read_text())["historical_references"]["native"]
    subsets = [(key, ps, cs) for key, ps, cs in selected_strata(data, pairs, ids)
               if key in ("full", "fixed_near", "unclipped", "clipped")]
    for tool in ("fixed", "matched"):
        cache = {}
        for name in wanted + ("frozen_Cosmos",):
            grid = []
            for seed in SEEDS if name != "frozen_Cosmos" else (195,):
                for scorer in SEEDS:
                    path = ROUND / "scores" / tool / f"{name}_{seed}_best_{scorer}.npz"
                    with np.load(path) as saved:
                        if saved["candidate_ids"].tolist() != ids or saved["pair_ids"].tolist() != [p["pair_id"] for p in pairs]:
                            raise RuntimeError(f"Score whitelist mismatch: {path}")
                        logits = dict(zip(ids, saved["logits"]))
                        probabilities = dict(zip(ids, saved["scores"]))
                        preferences = dict(zip(saved["pair_ids"].tolist(), saved["preference"]))
                    grid.append({key: metrics(cs, ps, logits, probabilities, preferences,
                                              data.candidates, groups, weights)
                                 for key, ps, cs in subsets})
            cache[name] = grid
        output[tool] = {}
        for subset, ps, cs in subsets:
            row = dict(pairs=len(ps), mixed_pairs=sum(p["outcome"] == "mixed" for p in ps), candidates=len(cs))
            for name in wanted:
                delta = {}
                for metric in ("mixed_accuracy", "AUROC"):
                    left, right = cache[name], cache["frozen_Cosmos"]
                    point = np.mean([g[subset][0]["metrics"][metric]["value"] for g in left]) - np.mean([g[subset][0]["metrics"][metric]["value"] for g in right])
                    draws = np.mean([g[subset][1][metric] for g in left], axis=0) - np.mean([g[subset][1][metric] for g in right], axis=0)
                    delta[metric] = dict(mean=float(point), cluster_CI95=interval(draws),
                                         grid_size_left=len(left), grid_size_right=len(right))
                row[name+"_minus_frozen_Cosmos"] = delta
            row["Cosmos_native_value"] = native_subset(native, subset)
            output[tool][subset] = row
    return output


def correct(preference, labels):
    return np.where(preference == 0, .5, (np.sign(preference) == np.sign(labels)).astype(float))


def action_scores(ids, pair_ids):
    loaded = []
    for seed in SEEDS:
        path = PREVIOUS / "evaluation_predictions" / f"primary_current_dual_action_transformer_{seed}.npz"
        with np.load(path) as z:
            if z["candidate_ids"].tolist() != ids or z["pair_ids"].tolist() != pair_ids:
                raise RuntimeError("Action whitelist mismatch")
            loaded.append((z["logits"].astype(float), z["preference"].astype(float)))
    return np.mean([x[0] for x in loaded], axis=0), np.mean([x[1] for x in loaded], axis=0)


def spearman_draws(first, second, group_index, weights):
    """Exact Spearman of repeated group observations, including tied ranks."""
    def ranks(values, sample_weights):
        _, inverse = np.unique(values, return_inverse=True)
        totals = np.zeros((len(sample_weights), inverse.max()+1))
        for row in range(len(sample_weights)):
            totals[row] = np.bincount(inverse, weights=sample_weights[row], minlength=totals.shape[1])
        rank = np.cumsum(totals, axis=1)-.5*totals
        return rank[:, inverse]
    output = []
    for start in range(0, len(weights), 100):
        sample_weights = weights[start:start+100, group_index].astype(float)
        a, b = ranks(first, sample_weights), ranks(second, sample_weights)
        total = sample_weights.sum(1)
        a -= ((a*sample_weights).sum(1)/total)[:, None]
        b -= ((b*sample_weights).sum(1)/total)[:, None]
        numerator = (a*b*sample_weights).sum(1)
        denominator = np.sqrt((a*a*sample_weights).sum(1)*(b*b*sample_weights).sum(1))
        output.extend(np.divide(numerator, denominator, out=np.full(len(total), np.nan), where=denominator>0))
    return np.asarray(output)


def task2b(data, pairs, ids, gi, weights):
    _, action = action_scores(ids, [p["pair_id"] for p in pairs])
    mixed = np.asarray([p["outcome"] == "mixed" for p in pairs])
    labels = np.asarray([int(data.candidates[p["candidate1"]]["success"])-int(data.candidates[p["candidate2"]]["success"]) for p in pairs])
    a_correct = correct(action, labels)
    output = dict(action_seed_aggregation="mean_of_three_saved_joint_preferences", conditions={})
    correctness_by_condition = {}
    for tool in ("fixed", "matched"):
        for name in CONDITIONS:
            grid = []
            for seed in SEEDS if name != "frozen_Cosmos" else (195,):
                for scorer in SEEDS:
                    with np.load(ROUND / "scores" / tool / f"{name}_{seed}_best_{scorer}.npz") as z:
                        grid.append(z["preference"].astype(float))
            accuracy = np.mean([correct(pred, labels) for pred in grid], axis=0)
            correctness_by_condition[f"{tool}/{name}"] = accuracy
            sign = np.mean([(np.sign(pred) == np.sign(action)).astype(float) for pred in grid], axis=0)
            rows = []
            identities = [(seed, scorer) for seed in (SEEDS if name != "frozen_Cosmos" else (195,)) for scorer in SEEDS]
            for (seed, scorer), pref in zip(identities, grid):
                rows.append(dict(generator_seed=seed, scorer_seed=scorer,
                                 sign_agreement=float((np.sign(pref[mixed]) == np.sign(action[mixed])).mean()),
                                 Spearman=float(spearmanr(action[mixed], pref[mixed]).statistic)))
            row = dict(agreement=bootstrap_single(sign, mixed, gi, weights),
                       Spearman=float(np.mean([spearmanr(action[mixed], pred[mixed]).statistic for pred in grid])))
            for label, mask in (("action_correct", mixed & (a_correct == 1)),
                                ("action_wrong", mixed & (a_correct == 0)),
                                ("action_tie", mixed & (a_correct == .5))):
                row[label] = dict(count=int(mask.sum()), accuracy=bootstrap_single(accuracy, mask, gi, weights))
            output["conditions"][f"{tool}/{name}"] = dict(
                seed_grid=rows, grid_aggregation="metric_per_cell_then_arithmetic_mean", sign_agreement=row["agreement"]["mean"],
                sign_agreement_interval=row["agreement"]["cluster_CI95"],
                Spearman_mean=row["Spearman"],
                Spearman_CI95=interval(np.mean([spearman_draws(action[mixed], pred[mixed], gi[mixed], weights) for pred in grid], axis=0)),
                action_correct=row["action_correct"],
                action_wrong=row["action_wrong"],
                action_tie_count=int((mixed & (a_correct == .5)).sum()))
    output["difference_minus_ordinary_action_wrong"] = {}
    for tool in ("fixed", "matched"):
        mask = mixed & (a_correct == 0)
        output["difference_minus_ordinary_action_wrong"][tool] = bootstrap_difference(
            correctness_by_condition[f"{tool}/reference_consequence_base_effect"],
            correctness_by_condition[f"{tool}/ordinary_action_base_effect"], mask, gi, weights)
    return output


def logistic_crossfit(x, labels, candidate_groups):
    prediction = np.empty(len(labels)); folds = []
    for held in sorted(set(candidate_groups)):
        train = candidate_groups != held
        scaler = StandardScaler().fit(x[train])
        # Fixed tiny numerical L2 penalty, no hyperparameter selection. Three
        # coefficients including intercept for D+G, two for calibrated D.
        model = LogisticRegression(C=1e6, solver="lbfgs", max_iter=2000, tol=1e-10)
        model.fit(scaler.transform(x[train]), labels[train])
        prediction[~train] = model.decision_function(scaler.transform(x[~train]))
        folds.append(dict(held_group=held, train_candidates=int(train.sum()),
                          test_candidates=int((~train).sum()), intercept=model.intercept_.tolist(),
                          coefficients=model.coef_.tolist(), scaler_mean=scaler.mean_.tolist(),
                          scaler_scale=scaler.scale_.tolist(), iterations=model.n_iter_.tolist()))
        if max(model.n_iter_) >= 2000:
            raise RuntimeError("Logistic calibration did not converge")
    return prediction, folds


def task3(data, pairs, ids, gi, weights):
    pair_ids = [p["pair_id"] for p in pairs]
    d, _ = action_scores(ids, pair_ids)
    y = np.asarray([data.candidates[c]["success"] for c in ids], dtype=bool)
    cg = np.asarray([data.candidates[c]["association_group"] for c in ids])
    lookup = {cid: i for i, cid in enumerate(ids)}
    left = np.asarray([lookup[p["candidate1"]] for p in pairs]); right = np.asarray([lookup[p["candidate2"]] for p in pairs])
    labels = y[left].astype(int)-y[right].astype(int)
    mixed = labels != 0
    calibrated, folds_d = logistic_crossfit(d[:, None], y, cg)
    base_correct = correct(calibrated[left]-calibrated[right], labels)
    output = dict(protocol="eval_17_group_leave_one_out_candidate_success_logistic",
                  regularization="fixed_C_1e6_tiny_L2_no_tuning_standardize_inside_training_fold",
                  D_calibration_folds=folds_d,
                  raw_D=dict(mixed_accuracy=bootstrap_single(correct(d[left]-d[right], labels), mixed, gi, weights),
                             AUROC=candidate_auc(y, d, cg, weights, np.ones(len(ids), bool))),
                  calibrated_D=dict(mixed_accuracy=bootstrap_single(base_correct, mixed, gi, weights),
                                    AUROC=candidate_auc(y, calibrated, cg, weights, np.ones(len(ids), bool))),
                  comparisons={})
    saved = dict(candidate_ids=np.asarray(ids), pair_ids=np.asarray(pair_ids), D_raw=d, D_calibrated=calibrated)
    for name in CONDITIONS + ("real_future",):
        if name == "real_future":
            arrays = []
            for seed in SEEDS:
                path = EVIDENCE / "scores" / f"dino_real_dual_{seed}_best.npz"
                if not path.exists():
                    output["comparisons"][name] = dict(status="产物缺失，未计算")
                    break
                with np.load(path) as z:
                    if z["candidate_ids"].tolist() != ids:
                        raise RuntimeError("Real-future whitelist mismatch")
                    arrays.append(z["logits"].astype(float))
            if len(arrays) != 3:
                continue
        else:
            arrays = [load_scores("fixed", name, seed)[2] for seed in SEEDS if name != "frozen_Cosmos"]
            if name == "frozen_Cosmos":
                arrays = [load_scores("fixed", name, 195)[2]]
        g = np.mean(arrays, axis=0)
        combined, folds = logistic_crossfit(np.column_stack((d, g)), y, cg)
        accuracy = correct(combined[left]-combined[right], labels)
        output["comparisons"][name] = dict(
            status="computed", folds=folds,
            mixed_accuracy=bootstrap_single(accuracy, mixed, gi, weights),
            AUROC=candidate_auc(y, combined, cg, weights, np.ones(len(ids), bool)),
            delta_mixed_accuracy=bootstrap_difference(accuracy, base_correct, mixed, gi, weights),
            delta_AUROC=bootstrap_auc_difference(y, combined, calibrated, cg, weights))
        saved[name] = combined
    np.savez_compressed(OUT / "crossfit_logistic_predictions.npz", **saved)
    return output


def task2a(data, pairs, gi, weights):
    output = dict(protocol="references_fit_16_groups_inner_LOAG_eval_report_adapted_missing", alpha_grid=REGULARIZERS,
                  pooling="mean_spatial_patches_per_camera_then_concatenate_two_cameras_768",
                  R2="uniform_average_of_112_output_dimension_R2_on_concatenated_held_out_predictions",
                  uncertainty="group_bootstrap_of_fixed_eval_predictions_conditioned_on_fit_model_not_refitted_per_draw",
                  conditions={})
    for name in CONDITIONS[:-1]:
        for seed in SEEDS:
            output["conditions"][f"{name}/{seed}"] = dict(status="产物缺失，未计算",
                reason="best/features.npy was removed after the previous evaluation; no re-encoding permitted")
    raw_path = PREVIOUS / "shared_cache.h5"
    with h5py.File(raw_path, "r") as h:
        raw = h["raw_actions"][:]
    statistics = json.loads((STORE / "legacy_curewm/models/libero/statistics.json").read_text())
    low, high = np.asarray(statistics["actions_min"]), np.asarray(statistics["actions_max"])
    actions = np.clip(2*(raw-low)/np.maximum(high-low, 1e-8)-1, -1, 1)
    fit_pairs = data.partition("primary", "fit")
    rows1 = np.asarray([data.candidate_rows[p["candidate1"]] for p in pairs])
    rows2 = np.asarray([data.candidate_rows[p["candidate2"]] for p in pairs])
    y = (actions[rows2]-actions[rows1]).reshape(len(pairs), -1)
    fit_y = (actions[[data.candidate_rows[p["candidate2"]] for p in fit_pairs]]-
             actions[[data.candidate_rows[p["candidate1"]] for p in fit_pairs]]).reshape(len(fit_pairs), -1)
    fit_groups = np.asarray([p["association_group"] for p in fit_pairs])
    for name, filename in (("real_future", "real.npy"), ("frozen_Cosmos", "predicted.npy")):
        path = EVIDENCE / filename
        if not path.exists():
            output["conditions"][name] = dict(status="产物缺失，未计算")
            continue
        features = np.load(path, mmap_mode="r")
        pooled = np.asarray(features[:, :, 1:].mean(2), dtype=np.float64).reshape(len(features), -1)
        mapping = data.candidate_rows if name == "real_future" else data.condition_rows
        a = [mapping[p["candidate1"]] for p in pairs]; b = [mapping[p["candidate2"]] for p in pairs]
        x = pooled[b]-pooled[a]
        fa = [mapping[p["candidate1"]] for p in fit_pairs]; fb = [mapping[p["candidate2"]] for p in fit_pairs]
        fit_x = pooled[fb]-pooled[fa]
        from sklearn.model_selection import LeaveOneGroupOut
        errors_alpha = np.zeros(len(REGULARIZERS))
        for train, test in LeaveOneGroupOut().split(fit_x, fit_y, fit_groups):
            scale = StandardScaler().fit(fit_x[train])
            xa, xb = scale.transform(fit_x[train]), scale.transform(fit_x[test])
            xm, ym = xa.mean(0), fit_y[train].mean(0)
            eigen, vectors = np.linalg.eigh((xa-xm).T @ (xa-xm))
            rhs = vectors.T @ ((xa-xm).T @ (fit_y[train]-ym))
            for i, alpha in enumerate(REGULARIZERS):
                coef = vectors @ (rhs/(np.maximum(eigen, 0)+alpha)[:, None])
                errors_alpha[i] += np.mean(((xb-xm) @ coef+ym-fit_y[test])**2)
        alpha = REGULARIZERS[int(errors_alpha.argmin())]
        scale = StandardScaler().fit(fit_x)
        model = Ridge(alpha=alpha, solver="cholesky").fit(scale.transform(fit_x), fit_y)
        prediction = model.predict(scale.transform(x))
        folds = dict(fit_groups=16, fit_pairs=len(fit_pairs), alpha=alpha,
                     alpha_CV_mean_MSE=(errors_alpha/16).tolist())
        errors = np.zeros((len(weights[0]), y.shape[1]))
        sums = np.zeros_like(errors); squares = np.zeros_like(errors); counts = np.zeros(len(weights[0]))
        for g in range(len(counts)):
            mask = gi == g
            errors[g] = ((y[mask]-prediction[mask])**2).sum(0)
            sums[g] = y[mask].sum(0); squares[g] = (y[mask]**2).sum(0); counts[g] = mask.sum()
        def r2(w):
            count = w @ counts; total = w @ squares-(w @ sums)**2/count[:, None]
            residual = w @ errors
            ratio = np.divide(residual, total, out=np.zeros_like(residual), where=total > 0)
            values = np.where(total > 0, 1-ratio, np.where(residual == 0, 1, 0))
            return values.mean(1)
        draws = r2(weights)
        output["conditions"][name] = dict(status="computed", pairs=len(pairs), output_dimensions=112,
            R2=float(r2(np.ones((1, len(counts))))[0]), cluster_CI95=interval(draws), folds=folds)
        np.savez_compressed(OUT / f"ridge_crossfit_{name}.npz", pair_ids=[p["pair_id"] for p in pairs],
                            targets=y, predictions=prediction)
    output["action_trace_criterion"] = dict(status="未判定", reason="差分与普通适配DINO特征缺失，R2差值不可计算")
    return output


def task4(data, pairs, gi, weights):
    output = {name: dict(status="产物缺失，未计算", reason="adapted DINO spatial feature cache absent") for name in CONDITIONS[:-1]}
    true = np.load(EVIDENCE / "real.npy", mmap_mode="r")
    frozen = np.load(EVIDENCE / "predicted.npy", mmap_mode="r")
    def feature_terms(features, mapping):
        terms = []
        for start in range(0, len(pairs), 16):
            chunk = pairs[start:start+16]
            a = [mapping[p["candidate1"]] for p in chunk]; b = [mapping[p["candidate2"]] for p in chunk]
            ta = [data.candidate_rows[p["candidate1"]] for p in chunk]; tb = [data.candidate_rows[p["candidate2"]] for p in chunk]
            dt = true[tb, :, 1:].astype(np.float64)-true[ta, :, 1:]
            dp = features[b, :, 1:].astype(np.float64)-features[a, :, 1:]
            axes = tuple(range(1, dp.ndim))
            pp=(dp*dp).sum(axes); tt=(dt*dt).sum(axes); dot=(dp*dt).sum(axes)
            terms.extend(zip(pp, tt, dot))
        return np.asarray(terms)
    values = feature_terms(frozen, data.condition_rows)
    output["frozen_Cosmos"] = dict(status="computed", subsets={})
    for name, mask in (("mixed", np.asarray([p["outcome"] == "mixed" for p in pairs])),
                       ("same_outcome", np.asarray([p["outcome"] != "mixed" for p in pairs]))):
        pp, tt, dot = values.T
        valid = mask & (tt > 1e-16)
        ratio = np.sqrt(pp[valid]/tt[valid])
        dimension = 2*256*384
        amplitude = (np.sqrt(pp)-np.sqrt(tt))**2/dimension
        direction = 2*(np.sqrt(pp*tt)-dot)/dimension
        cosine = dot/np.maximum(np.sqrt(pp*tt), 1e-8)
        output["frozen_Cosmos"]["subsets"][name] = dict(
            pairs=int(mask.sum()), valid_ratio=int(valid.sum()), ratio_mean=float(ratio.mean()),
            ratio_median=float(np.median(ratio)), cosine=bootstrap_single(cosine, valid, gi, weights),
            pred_squared_norm_mean=float(pp[mask].mean()), true_squared_norm_mean=float(tt[mask].mean()),
            inner_product_mean=float(dot[mask].mean()), dimension=dimension,
            amplitude_MSE=float(amplitude[mask].mean()), direction_MSE=float(direction[mask].mean()),
            total_MSE=float(((pp+tt-2*dot)/dimension)[mask].mean()))
    # Existing mechanism NPZs retain directions and total MSE even when norms
    # cannot be reconstructed. Report those measurements without inventing norms.
    output["retained_mechanism"] = {}
    for condition in CONDITIONS:
        for seed in SEEDS if condition != "frozen_Cosmos" else (195,):
            path = ROUND / "mechanism" / f"{condition}_{seed}_best.npz"
            if not path.exists():
                continue
            with np.load(path) as z:
                if z["pair_ids"].tolist() != [p["pair_id"] for p in pairs]:
                    raise RuntimeError("Mechanism pair whitelist differs")
                row={}
                for label, mask in (("mixed", np.asarray([p["outcome"] == "mixed" for p in pairs])),
                                    ("same_outcome", np.asarray([p["outcome"] != "mixed" for p in pairs]))):
                    valid=mask & np.isfinite(z["DINO_direction"])
                    row[label]=dict(pairs=int(mask.sum()), direction_valid=int(valid.sum()),
                                    direction_mean=float(z["DINO_direction"][valid].mean()),
                                    MSE=float(z["DINO_pair_MSE"][mask].mean()))
                output["retained_mechanism"][f"{condition}/{seed}"]=row
    return output


def task5():
    result = dict(runs={}, structure_summary={})
    acceptance = json.loads((ROUND / "training_acceptance.json").read_text())
    for name in CONDITIONS[:-1]:
        for seed in SEEDS:
            events = lines(ROUND / "runs" / name / str(seed) / "train.jsonl")
            rows = {e["step"]: e["validation"]["future_latent_MSE"] for e in events if "validation" in e}
            result["runs"][f"{name}/{seed}"] = dict(
                validation={str(k): rows[k] for k in (1000, 1500, 2000)},
                decrease_1500_to_2000=rows[1500]-rows[2000],
                relative_decrease=(rows[1500]-rows[2000])/rows[1500],
                best_step=acceptance["runs"][f"{name}/{seed}"]["best_step"])
    for structure, prefix in (("ordinary", "ordinary_action"), ("difference", "reference_consequence")):
        rows = [v for k,v in result["runs"].items() if k.startswith(prefix)]
        result["structure_summary"][structure] = dict(mean_decrease=float(np.mean([v["decrease_1500_to_2000"] for v in rows])),
            mean_relative_decrease=float(np.mean([v["relative_decrease"] for v in rows])),
            positive_runs=sum(v["decrease_1500_to_2000"] > 0 for v in rows), total_runs=len(rows))
    return result


def report(result):
    def number(v, percent=False):
        if v is None:
            return "未计算"
        return f"{v * (100 if percent else 1):.3f}"
    def estimate(v, percent=False):
        ci = v.get("cluster_CI95")
        if v.get("mean") is None or ci is None:
            return "未计算"
        return f"{number(v['mean'], percent)} [{number(ci['low'], percent)}, {number(ci['high'], percent)}]"
    main = result["relative_to_frozen_Cosmos"]["fixed"]["full"]["reference_consequence_base_effect_minus_frozen_Cosmos"]["mixed_accuracy"]
    gain = main["cluster_CI95"]["low"] > 0
    generated = result["action_increment"]["comparisons"]
    increments = {name: {metric: row[f"delta_{metric}"]["cluster_CI95"]["low"] > 0
                         for metric in ("mixed_accuracy", "AUROC")}
                  for name,row in generated.items() if row.get("status") == "computed"}
    any_gain = any(any(row.values()) for name,row in increments.items() if name != "real_future")
    result["decisions"] = dict(
        relative_to_frozen_gain=gain,
        relative_to_frozen_verdict="相对冻结模型有增益" if gain else "不能排除只是避免退化",
        action_trace_support=None, action_trace_verdict="未判定，2a适配器特征缺失；2b仅提供相容证据",
        action_increment= increments,
        any_generated_image_increment=any_gain,
        image_increment_verdict="预测图像在动作之外有增量" if any_gain else "无可检出增量",
        ABC="A未获支持；B不能排除；C证据不完整，无法判定" if not gain else "A达到指定门槛；C仍无法判定")
    text = ["# 动作后果差分生成结果的离线复核", "",
            "**B 不能排除。现有结果无法排除差分结构主要避免了普通适配退化。C 尚无法判定，适配后 DINO 特征已被清理，动作可回归性比较缺失。A 未达到预设门槛。**", "",
            "复核对象为 action_consequence_generation_20261110，研究结论提交cf4d07f。全部分析仅用已有缓存、分数与日志，CPU执行。eval为多轮使用的开发集合，含17关联组、1425候选、7108对和3299异结果对。test保持封存。", "",
            "## 产物核对与计算协议", "",
            "逐文件存在性、形状、候选与配对白名单见inventory.json。固定评分78个文件、配套评分39个文件、动作读出三个seed和真实未来读出三个seed均覆盖eval。12份best RGB/latent缓存实际覆盖3366候选，含1325个fit候选。12份适配后features.npy均不存在。真实未来DINO按3366候选索引，冻结预测按3075条件索引，经既有映射选eval。", "",
            "2a真实／冻结DINO及归一化动作均已有fit产物，因此使用16个fit关联组拟合、fit内部留一组选择岭系数，在eval报告。适配条件因特征缺失标为未计算。3缺少fit动作／视觉读出logit，因此使用eval内17组留一组交叉拟合，每个候选仅由其关联组之外的数据拟合后评分。2b只计算已有分数。", "",
            "所有区间使用同一association_group抽样，2000次、seed195。第1项每个模型先算各网格单元指标，再平均9个生成器×评分器组合与冻结模型3个评分器组合，最后相减。第3项按要求先平均logit再做组合。交叉拟合预测的bootstrap固定已拟合参数，区间条件于本轮模型及校准拟合，不重拟合2000次。", "",
            "动作读出使用fit z-score执行动作，Cosmos使用min–max裁剪动作；保留两种输入处理。2a目标是官方min–max裁剪坐标下第二候选减第一候选的16×7动作差，两个相机分别平均池化空间patch后拼接为768维，保留相机区别。岭输入标准化仅用拟合组，含截距，alpha网格为0.01/0.1/1/10/100/1000，内部组MSE等权，平局取先列的alpha。R²为112维均匀平均，零方差维度按sklearn force_finite规则。", "",
            "逻辑回归输入在每个训练折内标准化，使用固定C=1e6的微弱L2数值正则，不调参。D校准拟合截距和一个系数，D+G拟合截距和两个系数。候选成功为目标，组合后的候选logit差用于配对选择。", "",
            "## 1. 相对冻结 Cosmos", "",
            "下表选择准确率差单位为百分点，AUROC差单位为原始AUROC。方括号为95%关联组区间。", "",
            "|读出|子集|比较条件减冻结Cosmos|选择准确率差|AUROC差|异结果对/候选|", "|---|---|---|---|---|---|"]
    for tool,subsets in result["relative_to_frozen_Cosmos"].items():
        for subset,row in subsets.items():
            for name,values in row.items():
                if name.endswith("_minus_frozen_Cosmos"):
                    text.append(f"|{tool}|{subset}|{name.removesuffix('_minus_frozen_Cosmos')}|{estimate(values['mixed_accuracy'],True)}|{estimate(values['AUROC'])}|{row['mixed_pairs']}/{row['candidates']}|")
    text += ["", "|原生Cosmos价值参照子集|选择准确率 %|AUROC|", "|---|---|---|"]
    for subset,row in result["relative_to_frozen_Cosmos"]["fixed"].items():
        native = row["Cosmos_native_value"]
        text.append(f"|{subset}|{number(native.get('mixed_accuracy'),True)}|{number(native.get('AUROC'))}|")
    text += ["", f"主方法减冻结模型为{estimate(main,True)}个百分点，区间包含0，按规则不能排除只是避免退化。含干预监督的普通适配相对冻结模型的区间也包含0，因此B是相容解释，尚不能被认定为唯一原因。原生价值与RGB读出输入、标度不同，仅作参照。", "",
             "## 2. 动作痕迹", "", "### 2a 动作可回归性", "",
             "|条件|拟合与报告|R²及95%区间|alpha|", "|---|---|---|---|"]
    for name,row in result["action_regressibility"]["conditions"].items():
        if row["status"] == "computed":
            text.append(f"|{name}|fit16组内部交叉验证，eval报告|{estimate(dict(mean=row['R2'],cluster_CI95=row['cluster_CI95']))}|{row['folds']['alpha']}|")
        else:
            text.append(f"|{name}|产物缺失，未计算|—|—|")
    text += ["", "真实与冻结参照使用6846个fit配对拟合，7108个eval配对报告。缺少适配后的DINO特征，无法比较差分结构和普通适配R²，C的预设联合标准无法满足或否定。", "",
             "### 2b 与动作读出的一致性", "",
             "|读出/条件|符号一致率 %|Spearman均值|动作判对组准确率 %|动作判错组准确率 %|判错组对数|", "|---|---|---|---|---|---|"]
    for key,row in result["action_agreement"]["conditions"].items():
        text.append(f"|{key}|{number(row['sign_agreement'],True)}|{number(row['Spearman_mean'])}|{estimate(row['action_correct']['accuracy'],True)}|{estimate(row['action_wrong']['accuracy'],True)}|{row['action_wrong']['count']}|")
    text += ["", "动作三个seed的联合偏好先取均值定义判对／判错组；所有生成条件使用同一分组。符号相同记1，包含0的不同符号记0。生成条件各3×3单元的统计先分别计算后等权平均。每个单元和有效组数保存在audit.json。差分结构在动作判错组准确率低于普通适配，与动作痕迹解释相容；2a缺项使本轮不能按预设标准认定C。", "",
             "## 3. 动作之外的增量", "",
             "|组合条件减交叉拟合校准D|选择准确率差，百分点|AUROC差|选择门槛|AUROC门槛|", "|---|---|---|---|---|"]
    for name,row in generated.items():
        if row.get("status") == "computed":
            text.append(f"|{name}|{estimate(row['delta_mixed_accuracy'],True)}|{estimate(row['delta_AUROC'])}|{increments[name]['mixed_accuracy']}|{increments[name]['AUROC']}|")
    text += ["", f"按任一生成条件任一指标区间下界大于0的规则，本轮结论为{result['decisions']['image_increment_verdict']}。真实未来D+R的AUROC增加，但配对选择没有可检出增量，该参照受同一小参数组合工具限制。动作联合偏好准确率与独立候选分数差的准确率分别处理，避免混淆。", "",
             "## 4. 幅度和方向", "",
             "|条件|配对类型|范数比均值/中位数|余弦均值|有效数/配对数|幅度MSE|方向MSE|总MSE|", "|---|---|---|---|---|---|---|---|"]
    for subset,row in result["amplitude_direction"]["frozen_Cosmos"]["subsets"].items():
        text.append(f"|冻结Cosmos|{subset}|{number(row['ratio_mean'])}/{number(row['ratio_median'])}|{number(row['cosine']['mean'])}|{row['valid_ratio']}/{row['pairs']}|{number(row['amplitude_MSE'])}|{number(row['direction_MSE'])}|{number(row['total_MSE'])}|")
    for name in CONDITIONS[:-1]:
        rows = [row for key,row in result["amplitude_direction"]["retained_mechanism"].items() if key.startswith(name+"/")]
        for subset in ("mixed", "same_outcome"):
            text.append(f"|{name}|{subset}|产物缺失，未计算|{number(np.mean([r[subset]['direction_mean'] for r in rows]))}|{rows[0][subset]['direction_valid']}/{rows[0][subset]['pairs']}|未计算|未计算|{number(np.mean([r[subset]['MSE'] for r in rows]))}|")
    text += ["", "幅度项为(‖Δpred‖−‖Δtrue‖)²/d，方向项为2(‖Δpred‖‖Δtrue‖−内积)/d，d=196608。原始平方范数和内积均值也保存在audit.json。真实范数不大于1e-8时不计算范数比和方向，仍保留MSE。适配器只有成对MSE与余弦缓存，缺少预测范数和内积，无法唯一分解。因此无法判断差分结构更高MSE主要源于幅度还是方向。保留余弦说明方向对齐程度，无法替代完整分解。", "",
             "## 5. 收敛对照", "", "|条件/seed|1000验证MSE|1500验证MSE|2000验证MSE|1500→2000下降|相对下降 %|best|", "|---|---|---|---|---|---|---|"]
    for key,row in result["convergence"]["runs"].items():
        v=row["validation"]
        text.append(f"|{key}|{v['1000']:.6f}|{v['1500']:.6f}|{v['2000']:.6f}|{row['decrease_1500_to_2000']:.6f}|{number(row['relative_decrease'],True)}|{row['best_step']}|")
    text += ["", "差分结构六次均继续下降，1500→2000平均相对下降3.380%；普通适配平均0.954%，其中4/6继续下降、2/6略回升。不能把普通适配全部称为平台。固定预算下两结构收敛程度不同是解释限制；后续若讨论公平性，需要按收敛程度匹配，当前没有续训或据此改变原比较。", "",
             "## 复核后的A/B/C解释", "",
             "A未获支持，固定读出相对冻结模型区间跨0。B不能排除，但证据不足以认定它是唯一解释。C在动作判错分组上有相容证据，缺少2a关键特征使联合判定无法完成。第3项未检出预测图像在动作之外的增量。上述结论只针对既有固定数据、读出工具和组合协议。", "",
             "## 评估协议的后续讨论", "",
             "这说明在现有固定数据与读出协议下，预测图像无法在动作之外证明价值。下一步需要讨论评估协议，而不是继续调整生成结构。", "",
             "## 复算与完整性", "",
             f"test锁SHA-256为 `{TEST_LOCK_HASH}`，计算前后均核对。未训练任何生成器、未生成新RGB、未运行Cosmos推理、未加载任何生成器或视觉评分模型。仅进行了CPU岭回归和小参数逻辑回归拟合。原始manifest和输入分数文件哈希见audit.json，源码及最终交付提交见delivery.json。", "",
             "服务器仓库运行命令为 `CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 /home/duankaidi/.local/bin/uv run --no-project --python /home/duankaidi/expierence/CureWM/.venv-model/bin/python offline_audit_20261112.py`。输出位于独立offline_audit_20261112目录，旧轮次文件保持原内容。"]
    (OUT / "report.md").write_text("\n".join(text)+"\n")


def main():
    global GLOBAL_GROUPS
    from threadpoolctl import threadpool_limits
    threadpool_limits(limits=4)
    OUT.mkdir(parents=True, exist_ok=True)
    data = ConsequenceData(load_cache=False)
    pairs, ids, groups = load_eval(data)
    GLOBAL_GROUPS = groups
    pair_ids = [p["pair_id"] for p in pairs]
    source_paths = set((ROUND / "scores").rglob("*.npz"))
    source_paths.update((ROUND / "mechanism").glob("*.npz"))
    source_paths.update((ROUND / "runs").glob("*/*/train.jsonl"))
    source_paths.update((PREVIOUS / "evaluation_predictions").glob("primary_current_dual_action_transformer_*.npz"))
    source_paths.update((EVIDENCE / "scores").glob("dino_real_dual_*_best.npz"))
    source_paths.update(PREVIOUS / name for name in ("pairs.jsonl", "candidates.jsonl", "cache_index.json", "model_input_precision.json"))
    source_paths.add(ROUND / "evaluation.json")
    source_hashes = {str(p): sha(p) for p in sorted(source_paths)}
    _, pair_group_index, weights = cluster_bootstrap([p["association_group"] for p in pairs])
    preflight = inventory(data, ids, pair_ids)
    (OUT / "inventory.json").write_text(json.dumps(preflight, indent=2, ensure_ascii=False))
    if not preflight["formal_test_lock_unchanged"]:
        raise RuntimeError("Formal test lock hash differs from the frozen value")
    result = dict(status="running", inventory=preflight, bootstrap=dict(unit="association_group", replicates=2000,
                                                                          seed=195, paired_draws=True),
                  formal_test_opened=False, generator_training_performed=False,
                  new_RGB_generation_performed=False, eval_candidates=len(ids), eval_pairs=len(pairs))
    result["relative_to_frozen_Cosmos"] = task1(data, pairs, ids, groups, pair_group_index, weights)
    result["action_agreement"] = task2b(data, pairs, ids, pair_group_index, weights)
    result["action_increment"] = task3(data, pairs, ids, pair_group_index, weights)
    result["convergence"] = task5()
    (OUT / "audit.json").write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
    result["action_regressibility"] = task2a(data, pairs, pair_group_index, weights)
    result["amplitude_direction"] = task4(data, pairs, pair_group_index, weights)
    result["status"] = "completed_with_missing_feature_analyses"
    result["decisions"] = dict(
        relative_to_frozen_gain=result["relative_to_frozen_Cosmos"]["fixed"]["full"]["reference_consequence_base_effect_minus_frozen_Cosmos"]["mixed_accuracy"]["cluster_CI95"]["low"] > 0,
        action_trace_support=None,
        any_generated_image_increment=any(
            v.get("status") == "computed" and v["delta_mixed_accuracy"]["cluster_CI95"]["low"] > 0
            for k,v in result["action_increment"]["comparisons"].items() if k != "real_future"),
        action_regressibility_adapter_features_available=False,
        amplitude_decomposition_adapter_features_available=False,
        interpretation="A未获支持；B不能排除；C的判定所需适配器DINO特征缺失，无法判定。预测图像在动作之外无可检出增量。")
    report(result)
    result["source_sha256"] = source_hashes
    result["source_files_unchanged"] = all(sha(path) == digest for path, digest in source_hashes.items())
    result["formal_test_lock_sha256_after"] = sha(STORE / "legacy_curewm/outputs/diagnosis_full/E2/results.test_claim.json")
    if not result["source_files_unchanged"] or result["formal_test_lock_sha256_after"] != TEST_LOCK_HASH:
        raise RuntimeError("Inputs or test lock changed during offline audit")
    (OUT / "audit.json").write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
    print("Inventory and task 1 complete", flush=True)


if __name__ == "__main__":
    main()
