"""Render completed frozen-readout evidence without selecting new experiments."""
import argparse
import json
from pathlib import Path
import subprocess

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import sha
from consequence_storage import ROOT, dump
from consequence_readouts import MAIN_NAMES, ACTION, SINGLE, DUAL, MATCHED

NATIVE = "released_Cosmos_native_discounted_value"
NAMES = (NATIVE, *MAIN_NAMES, ACTION)
LABELS = {
    NATIVE: "Native Cosmos", SINGLE: "Single future Transformer",
    DUAL: "Dual future Transformer", MATCHED: "Matched dual future difference",
    ACTION: "Current and two actions Transformer",
}
SEEDS = (195, 196, 197)


def load(name):
    return json.loads((ROOT / name).read_text())


def entry(evaluation, pool, name, seed=None):
    return evaluation["pools"][pool][name if seed is None else f"{name}/{seed}"]


def aggregate(evaluation, pool, name, subset, metric):
    if name == NATIVE:
        result = entry(evaluation, pool, name)["strata"][subset]["metrics"].get(metric)
        return None if result is None else (result["value"], 0, result["cluster_CI95"])
    result = evaluation["aggregation"][f"{pool}/{name}/{subset}"].get(metric)
    return None if result is None else (
        result["mean"], result["seed_std"], result["cluster_CI95_of_three_seed_mean"])


def value(x, digits=4):
    return "NA" if x is None else f"{x:.{digits}f}"


def table(headers, rows):
    return ["| " + " | ".join(headers) + " |",
            "| " + " | ".join("---" for _ in headers) + " |",
            *["| " + " | ".join(map(str, row)) + " |" for row in rows], ""]


def audit():
    """Recompute reported point estimates from saved predictions and executed labels."""
    from sklearn.metrics import roc_auc_score
    from consequence_data import ConsequenceData
    from consequence_evaluate import strata

    evaluation, training = load("evaluation.json"), load("training.json")
    data = ConsequenceData(load_cache=False)
    complete, smoke, cache = load("training_complete.json"), load("smoke.json"), load("cache_status.json")
    protocol_hash = sha("consequence_protocol.yaml")
    if (evaluation["status"] != "passed" or complete["status"] != "passed"
            or smoke["status"] != "passed" or cache["status"] != "passed"):
        raise RuntimeError("Required experimental stages have not passed")
    if (evaluation["training_manifest_sha256"] != sha(ROOT / "training.json")
            or complete["training_sha256"] != sha(ROOT / "training.json")
            or evaluation["protocol_sha256"] != protocol_hash
            or complete["protocol_sha256"] != protocol_hash):
        raise RuntimeError("Result or training provenance mismatch")
    if evaluation["allowed_ablation_trigger"]["triggered"]:
        raise RuntimeError("Preregistered gain trigger fired: allowed ablations must finish before final audit")
    precision, pairs = data.precision, data.pairs
    train_groups = {p["association_group"] for p in pairs if p["split"] == "train"}
    eval_groups = {p["association_group"] for p in pairs if p["split"] == "eval"}
    if train_groups & eval_groups:
        raise RuntimeError("Association-group leakage")
    if sha(ROOT / "shared_cache.h5") != cache["shared_cache_sha256"]:
        raise RuntimeError("Shared cache changed after freezing")
    if cache["index_sha256"] != sha(ROOT / "cache_index.json"):
        raise RuntimeError("Shared cache index changed")
    expected = {f"{pool}/{name}/{seed}" for pool in ("primary", "wrist_tilt_holdout")
                for name in MAIN_NAMES + (ACTION,) for seed in SEEDS}
    if set(training) != expected or complete["runs"] != len(expected):
        raise RuntimeError("Formal run coverage is incomplete")
    schedule_hashes = {}
    checkpoints = {}
    for key, run in training.items():
        pool, name, seed = key.split("/")
        meta = run["metadata"]
        if (run["status"] != "passed" or run["step"] != data.protocol["training"]["steps"]
                or run["eval_checkpoint_selection"] or not run["fixed_endpoint"]
                or meta["stage"] != "formal" or meta["protocol_sha256"] != protocol_hash
                or meta["cache_index_sha256"] != sha(ROOT / "cache_index.json")
                or meta["readout_code_sha256"] != sha("consequence_readouts.py")
                or meta["data_code_sha256"] != sha("consequence_data.py")
                or meta["training_code_sha256"] != sha("consequence_train.py")):
            raise RuntimeError(f"Formal run protocol mismatch: {key}")
        if set(run["fit_groups"]) & (set(run["internal_validation_groups"]) | eval_groups):
            raise RuntimeError(f"Run group leakage: {key}")
        schedule_key = (pool, seed)
        schedule_hashes.setdefault(schedule_key, set()).add(meta["schedule_sha256"])
        checkpoint = ROOT / "runs" / pool / name / seed / "checkpoint.pt"
        checkpoints[key] = sha(checkpoint)
        if checkpoints[key] != run["checkpoint_sha256"]:
            raise RuntimeError(f"Checkpoint changed: {key}")
    if any(len(values) != 1 for values in schedule_hashes.values()):
        raise RuntimeError("Models did not share schedules")
    for (pool, seed), hashes in schedule_hashes.items():
        if sha(ROOT / f"schedule_{pool}_{seed}.npz") not in hashes:
            raise RuntimeError("Saved common schedule differs from training provenance")

    point_checks, maximum_error = 0, 0.0
    prediction_hashes = {}
    for pool in ("primary", "wrist_tilt_holdout"):
        pool_pairs = data.partition(pool, "eval")
        ids = sorted({p[k] for p in pool_pairs for k in ("candidate1", "candidate2")})
        for name in NAMES:
            for seed in (None,) if name == NATIVE else SEEDS:
                path = ROOT / "evaluation_predictions" / f"{pool}_{name}_{seed}.npz"
                prediction_hashes[path.name] = sha(path)
                with np.load(path) as raw:
                    if (raw["candidate_ids"].tolist() != ids
                            or raw["pair_ids"].tolist() != [p["pair_id"] for p in pool_pairs]):
                        raise RuntimeError("Prediction order or cohort changed")
                    scores = dict(zip(ids, raw["scores"].astype(float)))
                    logits = dict(zip(ids, raw["logits"].astype(float)))
                    preference = dict(zip(raw["pair_ids"].tolist(), raw["preference"].astype(float)))
                result = entry(evaluation, pool, name, seed)
                for subset, subset_pairs, subset_ids in strata(data, pool_pairs, ids):
                    expected_metrics = {}
                    if subset_ids:
                        y = np.asarray([data.candidates[cid]["success"] for cid in subset_ids], dtype=bool)
                        score = np.asarray([scores[cid] for cid in subset_ids])
                        if y.any():
                            expected_metrics["success_mean"] = score[y].mean()
                            expected_metrics["success_score_below_half"] = (score[y] < .5).mean()
                        if (~y).any():
                            expected_metrics["failure_mean"] = score[~y].mean()
                            expected_metrics["failure_mean_as_optimism"] = score[~y].mean()
                            expected_metrics["failure_score_at_least_half"] = (score[~y] >= .5).mean()
                        if y.any() and (~y).any():
                            expected_metrics["AUROC"] = roc_auc_score(y, score)
                            expected_metrics["success_minus_failure_gap"] = score[y].mean() - score[~y].mean()
                    if subset_pairs:
                        y1 = np.asarray([data.candidates[p["candidate1"]]["success"] for p in subset_pairs], dtype=float)
                        y2 = np.asarray([data.candidates[p["candidate2"]]["success"] for p in subset_pairs], dtype=float)
                        d = np.asarray([preference[p["pair_id"]] for p in subset_pairs])
                        independent = np.asarray([logits[p["candidate1"]] - logits[p["candidate2"]] for p in subset_pairs])
                        mixed = y1 != y2
                        expected_metrics["selected_success_all"] = np.where(d > 0, y1, np.where(d < 0, y2, (y1 + y2) / 2)).mean()
                        expected_metrics["success_success_coverage"] = (y1 * y2).mean()
                        expected_metrics["failure_failure_coverage"] = ((1 - y1) * (1 - y2)).mean()
                        if mixed.any():
                            correct = np.where(d == 0, .5, (np.sign(d) == np.sign(y1 - y2)).astype(float))
                            independent_correct = np.where(independent == 0, .5, (np.sign(independent) == np.sign(y1 - y2)).astype(float))
                            expected_metrics["mixed_accuracy"] = correct[mixed].mean()
                            expected_metrics["selected_success_mixed"] = correct[mixed].mean()
                            expected_metrics["independent_value_mixed_accuracy"] = independent_correct[mixed].mean()
                            expected_metrics["mixed_tie_fraction"] = (d[mixed] == 0).mean()
                    recorded = result["strata"][subset]["metrics"]
                    if {k for k, v in recorded.items() if v["value"] is not None} != set(expected_metrics):
                        raise RuntimeError(f"Metric coverage mismatch: {pool}/{name}/{seed}/{subset}")
                    for metric, reference in expected_metrics.items():
                        actual = recorded[metric]["value"]
                        if actual is None:
                            raise RuntimeError(f"Missing point estimate: {pool}/{name}/{seed}/{subset}/{metric}")
                        maximum_error = max(maximum_error, abs(float(reference) - actual))
                        point_checks += 1
    if maximum_error > 1e-12:
        raise RuntimeError(f"Independent raw-prediction metric reconstruction failed: {maximum_error}")
    pair_audit, interface_record, encoder = load("pair_audit.json"), load("interface_validation.json"), load("encoder_validation.json")
    reproduction, cleanup = load("migration_reproduction.json"), load("migration_cleanup.json")
    if (pair_audit["test_hdf5_opened"] or pair_audit["test_labels_accessed"]
            or precision["test_opened"] or evaluation["test_opened"] or cache["test_opened"]
            or not reproduction["storage_copy_predictions_bitwise_equal"]
            or reproduction["before_after_max_abs"] != 0 or reproduction["before_repeat_max_abs"] != 0
            or cleanup["data1"] != "not_accessed"):
        raise RuntimeError("Sealed-test or migration invariant failed")
    if interface_record["status"] != "passed" or encoder["status"] != "passed":
        raise RuntimeError("Actual action interface and pure RGB encoder evidence required")
    if (interface_record["trainable_parameters"] != 0 or interface_record["horizon"] != 16
            or interface_record["ground_truth_future_in_conditions"]
            or encoder["repeat_max_abs"] != 0 or encoder["production_camera_batch"] != 1
            or smoke["training_code_sha256"] != sha("consequence_train.py")
            or smoke["implementation_sha256"] != sha("consequence_readouts.py")
            or smoke["protocol_sha256"] != protocol_hash):
        raise RuntimeError("Action interface, encoder or smoke provenance is inconsistent")
    for model in smoke["models"].values():
        if (not model["all_parameter_tensors_effective"]
                or not model["exact_model_optimizer_step_and_all_four_RNG_restore"]
                or model["final_fixed_train_loss"] >= model["initial_fixed_train_loss"]
                or any(v != 0 for v in model["residuals"].values())):
            raise RuntimeError("Real-cache smoke invariant is not supported by evidence")
    report = load("report_status.json")
    if (report["evaluation_sha256"] != sha(ROOT / "evaluation.json")
            or report["report_sha256"] != sha(ROOT / "report.md")
            or report["figure_sha256"] != sha(ROOT / "comparison.png")):
        raise RuntimeError("Rendered report changed or is stale")
    dump("completion_audit.json", {
        "status": "passed_experiment_evidence_document_sync_and_interpretation_still_required",
        "all_24_run_checkpoints_sha256": checkpoints, "prediction_files_sha256": prediction_hashes,
        "shared_cache_sha256": cache["shared_cache_sha256"],
        "protocol_sha256": protocol_hash, "evaluation_sha256": sha(ROOT / "evaluation.json"),
        "independent_point_metric_reconstructions": point_checks,
        "point_estimate_max_abs_error": maximum_error, "point_error_tolerance": 1e-12,
        "CI_validation_scope": "known_answer_weighted_cluster_metric_checks_not_independent_full_CI_reconstruction",
        "source_groups": {"train": len(train_groups), "eval": len(eval_groups), "intersection": 0},
        "same_family_same_severity": "insufficient_zero_pairs_reported",
        "allowed_ablation_triggered": False, "test_samples_opened": 0, "test_labels_parsed": False,
        "data1": "not_accessed", "code_sha256": sha(Path(__file__)),
    })
    print(f"Evidence audit passed: {point_checks} independent point checks; maximum error {maximum_error}.")


def main():
    evaluation, training = load("evaluation.json"), load("training.json")
    if evaluation["status"] != "passed" or evaluation["test_opened"]:
        raise RuntimeError("A passed, sealed-test evaluation is required")
    if evaluation["training_manifest_sha256"] != sha(ROOT / "training.json"):
        raise RuntimeError("Training manifest changed after evaluation")
    if evaluation["protocol_sha256"] != sha("consequence_protocol.yaml"):
        raise RuntimeError("Protocol changed after evaluation")
    cache, smoke, delivery = load("cache_status.json"), load("smoke.json"), load("delivery.json")
    if cache["status"] != "passed" or smoke["status"] != "passed":
        raise RuntimeError("Cache and smoke must pass")
    report = [
        "# Frozen Cosmos and RGB encoder: consequence readout comparison", "",
        "All results below use the development eval pool. Formal test remains sealed. "
        "Scores use real episode-level executed success labels, not success at step 16. "
        "Candidate selection is offline and is not a closed-loop success rate.", "",
        "New heads predict binary success probabilities. Released Cosmos scores are "
        "one-step native discounted values and are not calibrated success probabilities. "
        "All new heads share generated RGB, a frozen pure-RGB Wan encoder, data, losses, "
        "source-balanced schedules and fixed 2000-step endpoints. No eval checkpoint selection.", "",
        "## Main and preregistered family holdout results", "",
        "Mean and sample standard deviation across seeds 195/196/197 are reported for "
        "new heads. Confidence intervals resample association groups 2000 times and retain "
        "candidate and pair reuse inside groups. They are intervals of the three-seed mean, "
        "not intervals from treating all pairs as independent. Native Cosmos has no "
        "readout-training seed replication.", "",
    ]
    for pool in ("primary", "wrist_tilt_holdout"):
        if NATIVE not in evaluation["pools"].get(pool, {}):
            report.extend([f"### {pool}", "", "Not executed: preregistered support insufficient.", ""])
            continue
        report.extend([f"### {pool}", ""])
        for subset in ("full", "fixed_near"):
            support = entry(evaluation, pool, NATIVE)["strata"][subset]
            report.extend([
                f"Subset `{subset}`: {support['candidate_groups']} candidate groups, "
                f"{support['pair_groups']} pair groups, {support['unique_candidates']} unique candidates, "
                f"{support['pairs']} pairs and {support['mixed_pairs']} mixed-outcome pairs.", "",
            ])
            rows = []
            for name in NAMES:
                auc = aggregate(evaluation, pool, name, subset, "AUROC")
                acc = aggregate(evaluation, pool, name, subset, "mixed_accuracy")
                selected = aggregate(evaluation, pool, name, subset, "selected_success_all")
                ci = acc[2]
                rows.append([LABELS[name], value(auc[0]), f"{value(acc[0])} +/- {value(acc[1])}",
                             f"[{value(ci['low'])}, {value(ci['high'])}]" if ci else "NA",
                             value(selected[0])])
            report.extend(table(["Readout", "AUROC mean", "Mixed accuracy mean +/- seed SD",
                                 "Mixed accuracy group CI95", "Selected success all"], rows))
            rows = []
            for name in MAIN_NAMES + (ACTION,):
                for seed in SEEDS:
                    metrics = entry(evaluation, pool, name, seed)["strata"][subset]["metrics"]
                    rows.append([LABELS[name], seed, value(metrics["AUROC"]["value"]),
                                 value(metrics["mixed_accuracy"]["value"]),
                                 value(metrics["independent_value_mixed_accuracy"]["value"])])
            report.extend(table(["Readout", "Seed", "AUROC", "Joint mixed accuracy",
                                 "Independent-value mixed accuracy"], rows))
        report.extend(["Paired differences use the same source-group draws for both models.", ""])
        rows = []
        for key, metrics in evaluation["differences"].items():
            if not key.startswith(pool + "/"):
                continue
            for metric, result in metrics.items():
                ci = result["paired_cluster_CI95"]
                rows.append([key[len(pool) + 1:], metric, value(result["mean_difference"]),
                             f"[{value(ci['low'])}, {value(ci['high'])}]" if ci else "NA"])
        report.extend(table(["Comparison", "Metric", "Mean difference", "Paired group CI95"], rows))

    report.extend(["## Absolute scores and threshold diagnostics", "",
                   "Means below average the three readout seeds; native values retain their "
                   "own discounted scale. Threshold is 0.5. Failure scores at least 0.5 "
                   "are false success predictions; successful candidates below 0.5 are misses.", ""])
    diagnostics = ("success_mean", "failure_mean", "success_minus_failure_gap",
                   "failure_score_at_least_half", "success_score_below_half")
    rows = []
    for name in NAMES:
        rows.append([LABELS[name], *[
            value(aggregate(evaluation, "primary", name, "full", metric)[0])
            for metric in diagnostics]])
    report.extend(table(["Readout", "Success mean", "Failure mean / optimism", "Score gap",
                         "Failure >= 0.5", "Success < 0.5"], rows))
    report.extend(["## Task, family, severity and clipping checks", "",
                   "Pair family/severity strata require both candidates to have unambiguous "
                   "singleton metadata and at least one candidate in the named category. "
                   "Candidate metrics use each candidate's own metadata. Clipped pair strata "
                   "mean at least one candidate was clipped. These cohorts therefore need "
                   "not contain the same candidate set as the corresponding pair set.", ""])
    strata = entry(evaluation, "primary", NATIVE)["strata"]
    rows = []
    for subset, support in strata.items():
        if subset in ("full", "fixed_near"):
            continue
        for name in NAMES:
            records = ([entry(evaluation, "primary", name)] if name == NATIVE else
                       [entry(evaluation, "primary", name, seed) for seed in SEEDS])
            numbers = []
            for metric in ("AUROC", "mixed_accuracy"):
                vals = [record["strata"][subset]["metrics"].get(metric, {}).get("value")
                        for record in records]
                numbers.append(value(float(np.mean(vals))) if all(x is not None for x in vals) else "NA")
            rows.append([subset, LABELS[name], support["candidate_groups"], support["mixed_pairs"], *numbers])
    report.extend(table(["Stratum", "Readout", "Candidate groups", "Mixed pairs",
                         "AUROC mean", "Mixed accuracy mean"], rows))
    report.extend(["Same-family and same-severity strict pairs are absent. That check has "
                   "insufficient data; no broader or relabeled cohort substitutes for it.", "",
                   "## Measured cost", "",
                   "Readout latency uses resident cached features, batch one pair, five warmups "
                   "and 20 measured CUDA-event repetitions. It excludes RGB generation and encoding. "
                   "The complete latency measurement below includes the official five-step "
                   "initialization, two one-step future generations and six camera encodes.", ""])
    rows = []
    for key, run in sorted(training.items()):
        if run.get("status") != "passed":
            continue
        pool, name, seed = key.split("/")
        latency = entry(evaluation, pool, name, int(seed))["cached_feature_latency"]
        rows.append([pool, LABELS[name], seed, run["trainable_parameters"],
                     f"{run['seconds_this_session']:.2f}", run["resumed_from"],
                     f"{run['peak_allocated_bytes'] / 2**30:.3f}",
                     f"{latency['both_independent_values']['mean_ms']:.3f}",
                     f"{latency['both_values_and_preference']['mean_ms']:.3f}"])
    report.extend(table(["Pool", "Readout", "Seed", "Trainable parameters", "Training seconds this session",
                         "Resume step", "Peak allocated GiB", "Both values ms", "Values + preference ms"], rows))
    report.extend([
        "Late holdout training shared GPU 0 with another workload: a 2026-11-09 "
        "resource snapshot recorded 18,740 MiB allocated to that other process while "
        "this task used about 1,900 MiB. Training wall times therefore include "
        "resource contention and are not controlled throughput comparisons. "
        "The other workload was left untouched. The snapshot is retained in pipeline.log. "
        "PyTorch peak allocation reports this task's tensors, not total device occupancy.", "",
    ])
    if any(r.get("resumed_from", 0) for r in training.values()):
        report.extend(["Some runs resumed. Session times above are not total training times; "
                       "earlier sessions must be added before reporting aggregate training cost.", ""])
    e2e = evaluation["end_to_end_cost"]
    rows = []
    for name in MAIN_NAMES:
        times = [row["models"][name]["end_to_end_wall_seconds"] for row in e2e["repeats"]]
        rows.append([LABELS[name], f"{np.mean(times):.4f}",
                     ", ".join(f"{x:.4f}" for x in times)])
    report.extend(table(["Readout", "Mean complete seconds per two-candidate query",
                         "Three measured repetitions seconds"], rows))
    report.extend([
        f"Generator load time, separately: {e2e['generator_model_load_seconds_separate_from_steady_state']:.2f} s. "
        f"Cache construction: {cache['elapsed_seconds_this_session']:.2f} s; "
        f"shared HDF5: {cache['shared_cache_bytes'] / 2**30:.3f} GiB. "
        "Three complete timings use a fixed train pair and are descriptive, not a workload-wide latency estimate.", "",
        f"Project apparent storage: {delivery['storage']['data3_total_apparent_bytes'] / 2**30:.3f} GiB. "
        "Historical raw migration and optimizer cleanup details remain in delivery.json. Data1 was not accessed.", "",
        "## Interpretation boundaries and next-step gate", "",
        f"Preregistered allowed-ablation trigger: **{evaluation['allowed_ablation_trigger']['triggered']}**. "
        f"Rule: `{evaluation['allowed_ablation_trigger']['rule']}`.", "",
        "A positive mean alone is not evidence of a stable architectural gain. Inspect all seeds, "
        "paired group intervals, fixed-near results and the preregistered wrist_tilt holdout. "
        "An action comparator can demonstrate that current/task/actions suffice for this dataset; "
        "it cannot establish which information a visual readout internally uses. "
        "The empty same-family/severity cohort prevents ruling out that shortcut.", "",
        "Clipped action conditions differ from original executed actions for affected candidates. "
        "Matching is soft feature correspondence, not validated optical flow or physical tracking. "
        "No generator dynamics were trained or improved; no physical causality or generalization "
        "to all world models is established. CureWM exports available locally are two-step smoke "
        "artifacts and do not constitute a paper-scale repair reference. No FACT training was run.", "",
        "## Provenance", "",
        f"- Protocol SHA-256: `{evaluation['protocol_sha256']}`",
        f"- Evaluation SHA-256: `{sha(ROOT / 'evaluation.json')}`",
        f"- Cache SHA-256: `{cache['shared_cache_sha256']}`",
        f"- Readout code SHA-256: `{evaluation['readout_code_sha256']}`",
        f"- Training Torch: `{next(iter(training.values()))['metadata']['torch_version']}`",
        f"- Evaluation Torch: `{evaluation['torch_version']}`",
        f"- Report code commit: `{subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()}`",
        "",
    ])
    (ROOT / "report.md").write_text("\n".join(report), encoding="utf-8")
    fig, axes = plt.subplots(2, 3, figsize=(17, 8), constrained_layout=True)
    colors = ("#5b6470", "#287c8e", "#b97028", "#276644", "#8f4352")
    panels = (("primary", "full"), ("primary", "fixed_near"), ("wrist_tilt_holdout", "full"))
    for col, (pool, subset) in enumerate(panels):
        for row, metric in enumerate(("mixed_accuracy", "AUROC")):
            ax = axes[row, col]
            for x, (name, color) in enumerate(zip(NAMES, colors)):
                mean, std, ci = aggregate(evaluation, pool, name, subset, metric)
                if mean is None:
                    continue
                if ci:
                    ax.vlines(x, ci["low"], ci["high"], color=color, linewidth=2)
                ax.scatter(x, mean, color=color, s=45, zorder=3)
                if name != NATIVE:
                    points = evaluation["aggregation"][f"{pool}/{name}/{subset}"][metric]["seeds"]
                    ax.scatter(np.arange(3) * .10 + x - .10, points, color=color, s=13, alpha=.65)
            ax.set_xticks(range(len(NAMES)), ["Native\nCosmos", "Single\nfuture", "Dual\nfuture",
                                             "Matched\ndifference", "Action\ncomparator"])
            ax.set_ylim(0, 1)
            ax.axhline(.5, color="#aaaaaa", linestyle="--", linewidth=.7)
            ax.set_ylabel("Mixed-outcome accuracy" if metric == "mixed_accuracy" else "Candidate AUROC")
            ax.set_title(f"{pool.replace('_', ' ')} / {subset.replace('_', ' ')}", fontsize=11)
            ax.grid(axis="y", alpha=.18)
    fig.suptitle("Frozen consequence readouts: three seeds and association-group 95% intervals", fontsize=14)
    fig.savefig(ROOT / "comparison.png", dpi=180)
    plt.close(fig)
    dump("report_status.json", {"status": "rendered_pending_final_audit",
                               "evaluation_sha256": sha(ROOT / "evaluation.json"),
                               "report_sha256": sha(ROOT / "report.md"),
                               "figure_sha256": sha(ROOT / "comparison.png"),
                               "code_sha256": sha(Path(__file__)),
                               "allowed_ablation_triggered": evaluation["allowed_ablation_trigger"]["triggered"],
                               "test_opened": False})
    print("Rendered report.md and comparison.png; final audit remains required.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    audit() if args.audit else main()
