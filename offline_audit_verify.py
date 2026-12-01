"""Independently recalculate saved offline audit claims without model inference."""
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from common import STORE, sha


def main():
    threadpool_limits(limits=4)
    root = STORE / "offline_audit_20261112"
    old = STORE / "action_consequence_generation_20261110"
    previous = STORE / "frozen_consequence_20261109"
    audit = json.loads((root / "audit.json").read_text())
    candidates = {v["candidate_id"]: v for v in map(json.loads, (previous / "candidates.jsonl").read_text().splitlines())}
    pair_lookup = {v["pair_id"]: v for v in map(json.loads, (previous / "pairs.jsonl").read_text().splitlines())}
    with np.load(root / "crossfit_logistic_predictions.npz") as z:
        ids = z["candidate_ids"].tolist()
        pids = z["pair_ids"].tolist()
        predictions = {key: z[key].copy() for key in z.files if key not in ("candidate_ids", "pair_ids")}
    pairs = [pair_lookup[p] for p in pids]
    groups = sorted({p["association_group"] for p in pairs})
    group_lookup = {name: i for i, name in enumerate(groups)}
    pg = np.asarray([group_lookup[p["association_group"]] for p in pairs])
    cg = np.asarray([group_lookup[candidates[c]["association_group"]] for c in ids])
    weights = np.random.default_rng(195).multinomial(17, np.ones(17)/17, size=2000)
    labels = np.asarray([candidates[c]["success"] for c in ids], bool)
    lookup = {cid: i for i,cid in enumerate(ids)}
    left = np.asarray([lookup[p["candidate1"]] for p in pairs])
    right = np.asarray([lookup[p["candidate2"]] for p in pairs])
    mixed = labels[left] != labels[right]
    desired = labels[left].astype(int)-labels[right].astype(int)
    def correctness(pref):
        return np.where(pref == 0, .5, (np.sign(pref) == desired).astype(float))
    def accuracy_draws(values):
        sums = np.bincount(pg[mixed], weights=values[mixed], minlength=17)
        count = np.bincount(pg[mixed], minlength=17)
        return values[mixed].mean(), (weights@sums)/(weights@count)
    errors = []
    def compare(point, draws, reported):
        ci = np.quantile(draws[np.isfinite(draws)], [.025, .975])
        error = max(abs(point-reported["mean"]), abs(ci[0]-reported["cluster_CI95"]["low"]),
                    abs(ci[1]-reported["cluster_CI95"]["high"]))
        errors.append(float(error))
        if error > 1e-12:
            raise RuntimeError(f"Independent saved-score metric differs by {error}")
    main_comparisons = {}
    for tool in ("fixed", "matched"):
        grid = {}
        for name, seeds in (("reference_consequence_base_effect", (195,196,197)), ("frozen_Cosmos", (195,))):
            cells = []
            for seed in seeds:
                for scorer in (195,196,197):
                    with np.load(old / "scores" / tool / f"{name}_{seed}_best_{scorer}.npz") as z:
                        if z["pair_ids"].tolist() != pids:
                            raise RuntimeError("Pair whitelist differs")
                        cells.append(accuracy_draws(correctness(z["preference"])))
            grid[name] = (np.mean([c[0] for c in cells]), np.mean([c[1] for c in cells], axis=0))
        point = grid["reference_consequence_base_effect"][0]-grid["frozen_Cosmos"][0]
        draws = grid["reference_consequence_base_effect"][1]-grid["frozen_Cosmos"][1]
        reported = audit["relative_to_frozen_Cosmos"][tool]["full"]["reference_consequence_base_effect_minus_frozen_Cosmos"]["mixed_accuracy"]
        compare(point, draws, reported)
        main_comparisons[tool] = dict(mean=float(point), CI95=np.quantile(draws,[.025,.975]).tolist())
    base = predictions["D_calibrated"]
    base_point, base_draws = accuracy_draws(correctness(base[left]-base[right]))
    # Weighted sklearn AUC is deliberately independent of the audit's rank-bin
    # implementation. Only 1425 candidate rows enter each draw.
    base_aucs = np.asarray([roc_auc_score(labels, base, sample_weight=w[cg]) for w in weights])
    increments = {}
    for name, row in audit["action_increment"]["comparisons"].items():
        if row.get("status") != "computed":
            continue
        pred = predictions[name]
        point, draws = accuracy_draws(correctness(pred[left]-pred[right]))
        compare(point-base_point, draws-base_draws, row["delta_mixed_accuracy"])
        aucs = np.asarray([roc_auc_score(labels,pred,sample_weight=w[cg]) for w in weights])
        compare(roc_auc_score(labels,pred)-roc_auc_score(labels,base), aucs-base_aucs, row["delta_AUROC"])
        increments[name] = dict(accuracy_difference=float(point-base_point),
                               AUROC_difference=float(roc_auc_score(labels,pred)-roc_auc_score(labels,base)))
    paths_unchanged = all(sha(path) == digest for path,digest in audit["source_sha256"].items())
    lock = STORE / "legacy_curewm/outputs/diagnosis_full/E2/results.test_claim.json"
    lock_hash = sha(lock)
    if not paths_unchanged or lock_hash != audit["inventory"]["expected_formal_test_lock_sha256"]:
        raise RuntimeError("Source or test lock changed")
    output = dict(status="passed", comparisons=main_comparisons, increments=increments,
                  maximum_absolute_error=max(errors), checked_estimates=len(errors),
                  test_lock_sha256=lock_hash, source_files_unchanged=paths_unchanged,
                  scope="two_full_main_comparison_CIs_and_all_crossfit_increment_point_and_CIs",
                  training_performed=False, model_inference_performed=False,
                  ridge_refit_performed=False, bootstrap_refits_performed=False)
    (root / "independent_recompute.json").write_text(json.dumps(output,indent=2))
    print(json.dumps(output,indent=2))


if __name__ == "__main__":
    main()
