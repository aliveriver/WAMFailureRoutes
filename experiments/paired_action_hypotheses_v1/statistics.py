"""Independent source-clustered scoring and exact event-family qualification."""
from __future__ import annotations

from collections import defaultdict
from typing import Iterable

import numpy as np

from .core import ContractError, EVENTS, EVENT_DIRECTIONS, Record, sha256


def brier(probabilities: Iterable[float], labels: Iterable[float]) -> float | None:
    p, y = np.asarray(list(probabilities), float), np.asarray(list(labels), float)
    return float(np.mean((p-y)**2)) if p.size else None


def log_loss(probabilities: Iterable[float], labels: Iterable[float]) -> float | None:
    p, y = np.clip(np.asarray(list(probabilities), float), 1e-12, 1-1e-12), np.asarray(list(labels), float)
    return float(-np.mean(y*np.log(p)+(1-y)*np.log(1-p))) if p.size else None


def mae(predictions: Iterable[float], labels: Iterable[float]) -> float | None:
    p, y = np.asarray(list(predictions), float), np.asarray(list(labels), float)
    return float(np.mean(np.abs(p-y))) if p.size else None


def binary_variance_target(values: Iterable[bool | int]) -> float:
    """Estimate Bernoulli outcome variance without a repeat-count bias."""
    samples = np.asarray(list(values), dtype=float)
    if (samples.ndim != 1 or len(samples) < 2 or not np.isfinite(samples).all() or
            not np.isin(samples, [0, 1]).all()):
        raise ContractError("binary variance target requires at least two finite 0/1 repeats")
    return float(np.var(samples, ddof=1))


def auroc(probabilities: Iterable[float], labels: Iterable[int]) -> float | None:
    p, y = np.asarray(list(probabilities), float), np.asarray(list(labels), int)
    pos, neg = p[y == 1], p[y == 0]
    if not len(pos) or not len(neg): return None
    return float((pos[:, None] > neg).mean() + .5 * (pos[:, None] == neg).mean())


def calibration_bins(probabilities: Iterable[float], labels: Iterable[float], *, bins: int = 10) -> list[dict]:
    p, y = np.asarray(list(probabilities), float), np.asarray(list(labels), float)
    if p.size != y.size or not p.size or not 0 <= p.min() <= p.max() <= 1:
        return []
    edges = np.linspace(0, 1, bins + 1)
    result = []
    for index in range(bins):
        selected = (p >= edges[index]) & ((p < edges[index + 1]) if index < bins - 1 else (p <= edges[index + 1]))
        if selected.any():
            result.append({"lower": float(edges[index]), "upper": float(edges[index + 1]),
                           "n": int(selected.sum()), "mean_prediction": float(p[selected].mean()),
                           "mean_observed": float(y[selected].mean())})
    return result


def regression_calibration_bins(predictions: Iterable[float], labels: Iterable[float], *, bins: int = 10) -> list[dict]:
    predicted = np.asarray(list(predictions), dtype=float)
    observed = np.asarray(list(labels), dtype=float)
    if (predicted.size != observed.size or not predicted.size or bins < 1 or
            not np.isfinite(predicted).all() or not np.isfinite(observed).all()):
        return []
    low, high = float(predicted.min()), float(predicted.max())
    if low == high:
        return [{"lower": low, "upper": high, "n": int(predicted.size),
                 "mean_prediction": low, "mean_observed": float(observed.mean())}]
    edges = np.linspace(low, high, bins + 1)
    result = []
    for index in range(bins):
        selected = (predicted >= edges[index]) & (
            (predicted < edges[index + 1]) if index < bins - 1 else (predicted <= edges[index + 1]))
        if selected.any():
            result.append({"lower": float(edges[index]), "upper": float(edges[index + 1]),
                           "n": int(selected.sum()), "mean_prediction": float(predicted[selected].mean()),
                           "mean_observed": float(observed[selected].mean())})
    return result


def _cluster_interval(groups: list[str], values: list[float]) -> list[float]:
    draws = cluster_bootstrap(groups, np.asarray(values, dtype=float), np.mean)
    return np.quantile(draws, [.025, .975]).tolist()


def _components(matrix: np.ndarray) -> tuple[float, float, int]:
    values = np.asarray(matrix)
    if values.ndim != 2 or min(values.shape) < 2 or not np.isfinite(values).all():
        raise ContractError("variance matrix must be finite 2-D with at least two candidates/repeats")
    candidate_count, repeat_count = values.shape
    if np.equal(values, np.floor(values)).all():
        rows = [sum(int(value) for value in row) for row in values]
        columns = [sum(int(values[row, column]) for row in range(candidate_count))
                   for column in range(repeat_count)]
        total = sum(rows)
        between = candidate_count * sum(value * value for value in rows) - total * total
        residual = (candidate_count * repeat_count * sum(int(value) ** 2 for value in values.flat)
                    - candidate_count * sum(value * value for value in rows)
                    - repeat_count * sum(value * value for value in columns) + total * total)
        if between < 0 or residual < 0:
            raise ContractError("invalid exact integer variance components")
        signed_numerator = (repeat_count - 1) * between - residual
        scale = candidate_count * repeat_count * (candidate_count - 1) * (repeat_count - 1)
        sigma_candidate = max(0.0, signed_numerator / (scale * repeat_count))
        sigma_repeat = residual / scale
        signed = (signed_numerator > 0) - (signed_numerator < 0)
    else:
        precise = values.astype(np.longdouble)
        grand = precise.mean(); row = precise.mean(axis=1); column = precise.mean(axis=0)
        residuals = precise - row[:, None] - column[None, :] + grand
        ms_candidate = repeat_count * np.sum((row-grand)**2) / (candidate_count-1)
        ms_repeat = np.sum(residuals**2) / ((candidate_count-1)*(repeat_count-1))
        sigma_candidate = max(0.0, float((ms_candidate-ms_repeat)/repeat_count))
        sigma_repeat = max(0.0, float(ms_repeat))
        signed = int(ms_candidate > ms_repeat) - int(ms_candidate < ms_repeat)
    return sigma_candidate, sigma_repeat, int(signed)


_integer_components = _components


def effective_state_count(matrices: dict[str, list[np.ndarray]]) -> dict[str, int]:
    return {name: sum(_components(matrix)[2] > 0 for matrix in values) for name, values in matrices.items()}


def eligible_event_family(event_matrices: dict[str, list[np.ndarray]], *, min_states: int = 10,
                          base_rate_bounds: tuple[float, float] = (.02, .98),
                          state_masks: dict[str, list[bool]] | None = None) -> dict:
    if type(min_states) is not int or min_states < 1:
        raise ContractError("min_states must be a positive integer")
    low, high = base_rate_bounds
    if not 0 <= low < high <= 1:
        raise ContractError("invalid base-rate bounds")
    result = {}
    if "E_drop" in event_matrices and "E_lift" not in event_matrices:
        raise ContractError("E_drop eligibility requires paired E_lift matrices")
    if "E_drop" in event_matrices and state_masks is not None and "E_drop" not in state_masks:
        raise ContractError("E_drop eligibility requires an explicit start-state mask")
    for name, matrices in event_matrices.items():
        if name not in EVENTS: raise ContractError(f"unknown event {name}")
        if name == "E_drop" and state_masks is None:
            raise ContractError("E_drop eligibility requires an explicit start-state mask")
        mask = (state_masks or {}).get(name, [True] * len(matrices))
        if len(mask) != len(matrices) or any(type(value) is not bool for value in mask):
            raise ContractError(f"invalid eligibility state mask for {name}")
        for matrix in matrices:
            values = np.asarray(matrix)
            if values.ndim != 2 or not np.isfinite(values).all():
                raise ContractError(f"invalid event matrix for {name}")
        included_matrices = [matrix for matrix, include in zip(matrices, mask) if include]
        flattened = np.concatenate([np.asarray(matrix).reshape(-1) for matrix in included_matrices]) if included_matrices else np.asarray([])
        if name == "E_hold":
            base = float(np.mean(flattened > 0)) if flattened.size else None
            base_ok = base is not None and base >= low
        elif name == "E_drop":
            lift_matrices = event_matrices["E_lift"]
            if len(lift_matrices) != len(matrices):
                raise ContractError("E_lift/E_drop state coverage mismatch")
            joints = []
            for lift, drop, include in zip(lift_matrices, matrices, mask):
                if not include:
                    continue
                lift, drop = np.asarray(lift), np.asarray(drop)
                if lift.shape != drop.shape:
                    raise ContractError("E_lift/E_drop matrix shape mismatch")
                joints.extend(((lift > 0) & (drop > 0)).reshape(-1).tolist())
            base = float(np.mean(joints)) if joints else None
            base_ok = base is not None and low <= base <= high
        else:
            base = float(np.mean(flattened)) if flattened.size else None
            base_ok = base is not None and low <= base <= high
        effective = sum(_components(matrix)[2] > 0 for matrix, include in zip(matrices, mask) if include)
        result[name] = {"effective_states": effective, "states_expected": len(included_matrices),
                        "base_rate": base, "eligible": effective >= min_states and base_ok,
                        "status": "eligible" if effective >= min_states and base_ok else "not_tested"}
    return result


effective_event_family = eligible_event_family


def exact_known_answer() -> dict:
    zero = np.zeros((3, 4), dtype=np.int64)
    one = zero.copy(); one[0, 0] = 1
    positive = np.asarray([[0,0,0,0],[1,1,1,1],[1,1,1,1]], dtype=np.int64)
    negative = np.asarray([[0,0,1,1],[0,0,1,1],[1,1,0,0]], dtype=np.int64)
    return {"zero_sign": _components(zero)[2], "single_cell_sign": _components(one)[2],
            "positive_sign": _components(positive)[2], "negative_sign": _components(negative)[2]}


def holm_stepdown(p_values: dict[str, float], intervals: dict[str, tuple[float, float]], *, alpha: float = .05,
                  bootstrap_draws: dict[str, np.ndarray] | None = None) -> dict:
    if set(p_values) != set(intervals): raise ContractError("Holm p-values/interval family mismatch")
    order = sorted(p_values, key=lambda key: (p_values[key], key)); blocked = False; tests = {}; passes = []
    for index, name in enumerate(order):
        threshold = alpha/(len(order)-index)
        if bootstrap_draws and name in bootstrap_draws:
            adjusted_interval = np.quantile(bootstrap_draws[name], [threshold/2, 1-threshold/2]).tolist()
        else:
            adjusted_interval = list(intervals[name])
        low, high = adjusted_interval
        own = p_values[name] <= threshold and low > 0
        status = "blocked_by_previous" if blocked else ("pass" if own else "fail")
        if status == "fail": blocked = True
        if status == "pass": passes.append(name)
        tests[name] = {"alpha": threshold, "interval": [low, high], "status": status}
    return {"order": order, "tests": tests, "passes": passes}


def eligible_holm_stepdown(p_values: dict[str, float], intervals: dict[str, tuple[float, float]], eligibility: dict,
                           *, alpha: float = .05,
                           bootstrap_draws: dict[str, np.ndarray] | None = None) -> dict:
    family = [name for name, item in eligibility.items() if item.get("eligible") is True]
    missing = set(family) - set(p_values) | (set(family) - set(intervals))
    if missing:
        raise ContractError(f"eligible Holm events lack results: {sorted(missing)}")
    selected_p = {name: p_values[name] for name in family}
    selected_ci = {name: intervals[name] for name in selected_p}
    if not selected_p: return {"order": [], "tests": {}, "passes": [], "family": [], "not_tested": sorted(eligibility)}
    selected_draws = {name: bootstrap_draws[name] for name in selected_p
                      if bootstrap_draws and name in bootstrap_draws}
    result = holm_stepdown(selected_p, selected_ci, alpha=alpha, bootstrap_draws=selected_draws)
    result["family"] = result["order"]; result["not_tested"] = sorted(set(eligibility)-set(selected_p))
    return result


def cluster_bootstrap(groups: list[str], values: np.ndarray, statistic, *, n: int = 2000, seed: int = 195) -> np.ndarray:
    groups = np.asarray(groups); values = np.asarray(values); unique = np.unique(groups)
    if not len(unique) or len(groups) != len(values) or values.ndim != 1:
        raise ContractError("invalid source-cluster bootstrap inputs")
    if len(unique) < 2:
        raise ContractError("source-cluster bootstrap requires at least two independent groups")
    if type(n) is not int or n < 1 or type(seed) is not int or seed < 0:
        raise ContractError("invalid source-cluster bootstrap configuration")
    if not np.isfinite(values).all(): raise ContractError("bootstrap values must be finite")
    means = np.array([values[groups == group].mean() for group in unique])
    sampled = np.random.default_rng(seed).choice(means, (n, len(unique)), replace=True)
    return sampled.mean(axis=1) if statistic is np.mean else np.array([statistic(row) for row in sampled])


def paired_source_bootstrap(groups: list[str], values: np.ndarray, *, n: int = 2000,
                            seed: int = 195) -> np.ndarray:
    """Bootstrap paired source-level differences using one shared source draw."""
    source_ids = np.asarray(groups)
    differences = np.asarray(values, dtype=float)
    if (differences.ndim != 1 or len(source_ids) != len(differences) or
            not np.isfinite(differences).all()):
        raise ContractError("invalid paired source bootstrap inputs")
    unique = np.unique(source_ids)
    if len(unique) < 2:
        raise ContractError("paired source bootstrap requires at least two independent groups")
    means = np.asarray([differences[source_ids == source].mean() for source in unique])
    sampled = np.random.default_rng(seed).choice(means, (n, len(means)), replace=True)
    return sampled.mean(axis=1)


def _source_mean(groups, values):
    grouped = defaultdict(list)
    for group, value in zip(groups, values):
        grouped[group].append(value)
    return float(np.mean([np.mean(items) for items in grouped.values()])) if grouped else None


def _eligible_start(row, event):
    return _is_eligible_start(row.initial_conditions, event)


def _is_eligible_start(initial_conditions, event):
    # The frozen estimand excludes already-contacting starts for L1 and already-
    # lifted starts for L2 only.  L3 and L4 retain every start state; in
    # particular, E_drop is defined during an already-lifted interval and its
    # base-rate gate uses the E_lift AND E_drop joint rate.
    return not ((event == 'E_contact' and initial_conditions['start_contact']) or
                (event == 'E_lift' and initial_conditions['start_lifted']))


def native_slot(source_group: str, state_id: str, candidate_count: int = 2) -> int:
    if type(candidate_count) is not int or candidate_count < 1:
        raise ContractError('native policy candidate count must be positive')
    seed = int(sha256([source_group, state_id, 195, 'native'])[:16], 16)
    return int(np.random.default_rng(seed).integers(candidate_count))


def bootstrap_one_sided_pvalue(draws: Iterable[float], *, zero_floor: bool = True) -> float:
    """Return the preregistered source-cluster bootstrap p-value.

    The Stage-0/Stage-2 convention is the fraction of paired bootstrap
    differences at or below zero, with an exact-zero floor of 1/(N+1).
    ``draws`` must therefore be the same resample series used for the reported
    interval; no additional sign-flip symmetry assumption is introduced.
    """
    values = np.asarray(list(draws), dtype=float)
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all():
        raise ContractError('invalid bootstrap differences')
    count = int(np.count_nonzero(values <= 0))
    if count == 0 and zero_floor:
        return float(1 / (len(values) + 1))
    return float(count / len(values))


def _rows_by_candidate(rows: Iterable[Record], repeat_ids: set[int]) -> dict[tuple[str, str, str], list[Record]]:
    grouped = defaultdict(list)
    for row in rows:
        if row.repeat_id in repeat_ids:
            if row.success is None or row.events is None: raise ContractError("outcome row required")
            grouped[row.candidate_key].append(row)
    return dict(grouped)


def _assert_full_candidate_coverage(expected: set, observed: set, description: str) -> None:
    if expected != observed:
        raise ContractError(f"{description} candidate coverage mismatch; missing={len(expected-observed)}, extra={len(observed-expected)}")


def evaluate_predictions(rows: list[Record], predictions: list[dict], *, evaluation_repeats: set[int],
                         selection_repeat_ids: set[int] | None = None,
                         expected_candidate_count: int = 3) -> dict:
    if not evaluation_repeats: raise ContractError("evaluation repeat set cannot be empty")
    if selection_repeat_ids and selection_repeat_ids & evaluation_repeats:
        raise ContractError("selection and evaluation repeats overlap")
    available_repeats = {row.repeat_id for row in rows}
    if not evaluation_repeats <= available_repeats or (selection_repeat_ids and not selection_repeat_ids <= available_repeats):
        raise ContractError("requested repeat column is absent")
    if len(evaluation_repeats) < 2:
        raise ContractError("reliability variance evaluation requires at least two independent repeats")
    eval_rows = _rows_by_candidate(rows, evaluation_repeats)
    prediction_map = {tuple(item["candidate_key"]): item["prediction"] for item in predictions}
    if len(prediction_map) != len(predictions): raise ContractError("duplicate prediction candidate identity")
    _assert_full_candidate_coverage(set(eval_rows), set(prediction_map), "prediction/evaluation")
    for key, prediction in prediction_map.items():
        if prediction.get("candidate_id") != key[2] or prediction.get("source_group") != key[0] or prediction.get("state_id") != key[1]:
            raise ContractError(f"prediction identity mismatch for {key}")
    for state, members in _by_state(eval_rows).items():
        if len(members) != expected_candidate_count: raise ContractError(f"candidate count mismatch in {state}")
        slots = {outcomes[0].candidate_slot for _, outcomes in members}
        if slots != set(range(expected_candidate_count)):
            raise ContractError(f"candidate slot coverage mismatch in {state}")
        if any(len(values)!=len(evaluation_repeats) or {row.repeat_id for row in values}!=evaluation_repeats for _,values in members):
            raise ContractError(f'duplicate or absent evaluation repetition in {state}')
    event_metrics = {}
    for event in EVENTS:
        probs, labels, label_groups = [], [], []
        for key, outcomes in eval_rows.items():
            if not _eligible_start(outcomes[0], event):
                continue
            predicted = prediction_map[key]["event_prediction"][event]
            for outcome in outcomes:
                probs.append(predicted); labels.append(outcome.events[event]); label_groups.append(key[0])
        if len(set(label_groups)) < 2:
            event_metrics[event] = {'n_repeat_labels': len(labels), 'source_groups': len(set(label_groups)), 'status': 'insufficient_sources'}
            continue
        if event == "E_hold":
            event_metrics[event] = {"n_repeat_labels": len(labels), "mae": _source_mean(label_groups, np.abs(np.subtract(probs, labels))), "brier": None,
                                    "log_loss": None, "auroc": None,
                                    "calibration_bins": regression_calibration_bins(probs, labels),
                                    "mae_source_cluster_ci95": _cluster_interval(
                                        label_groups, [abs(float(p) - float(y)) for p, y in zip(probs, labels)]),
                                    "constant_label": len(set(labels)) < 2}
        else:
            binary = [int(label) for label in labels]
            brier_losses = [(float(predicted) - label) ** 2 for predicted, label in zip(probs, binary)]
            log_losses = [-(label * np.log(np.clip(predicted, 1e-12, 1 - 1e-12)) +
                            (1 - label) * np.log(1 - np.clip(predicted, 1e-12, 1 - 1e-12)))
                          for predicted, label in zip(probs, binary)]
            event_metrics[event] = {"n_repeat_labels": len(labels), "brier": _source_mean(label_groups, brier_losses),
                                    "log_loss": _source_mean(label_groups, log_losses), "auroc": auroc(probs, binary),
                                    "calibration_bins": calibration_bins(probs, binary),
                                    "brier_source_cluster_ci95": _cluster_interval(label_groups, brier_losses),
                                    "log_loss_source_cluster_ci95": _cluster_interval(label_groups, log_losses),
                                    "constant_label": len(set(binary)) < 2}
    state_matrices = {event: [] for event in EVENTS}
    eligibility_masks = {event: [] for event in EVENTS}
    for state_members in _by_state(eval_rows).values():
        by_key = {key: outcomes for key, outcomes in state_members}
        for event in EVENTS:
            matrix = []
            for key, outcomes in sorted(by_key.items(), key=lambda item: item[1][0].candidate_slot):
                matrix.append([outcome.events[event] for outcome in sorted(outcomes, key=lambda item: item.repeat_id)])
            state_matrices[event].append(np.asarray(matrix))
            initial = state_members[0][1][0].initial_conditions
            eligibility_masks[event].append(_is_eligible_start(initial, event))
    eligibility = eligible_event_family(state_matrices, state_masks=eligibility_masks)
    event_metrics["eligibility"] = eligibility
    success_probs, success_labels, success_groups = [], [], []
    reliability_preds, reliability_targets, reliability_groups = [], [], []
    for key, outcomes in eval_rows.items():
        pred = prediction_map[key]
        successes = np.asarray([int(row.success) for row in outcomes], float)
        success_probs.extend([pred["success_probability"]] * len(successes)); success_labels.extend(successes.tolist())
        success_groups.extend([key[0]] * len(successes))
        reliability_preds.append(pred["repeat_variance_prediction"])
        reliability_targets.append(binary_variance_target(successes))
        reliability_groups.append(key[0])
    plug_mse=[(prediction_map[key]['success_probability']*(1-prediction_map[key]['success_probability'])-target)**2
              for key,target in zip(eval_rows,reliability_targets)]
    plug_draws=cluster_bootstrap(reliability_groups,np.asarray(plug_mse),np.mean)
    selection = selection_comparison(rows, prediction_map, evaluation_repeats=evaluation_repeats,
                                     selection_repeats=selection_repeat_ids)
    reliability_selection = reliability_selection_comparison(rows, prediction_map,
                                                               evaluation_repeats=evaluation_repeats,
                                                               selection_repeats=selection_repeat_ids)
    p_values, intervals = {}, {}
    for event in EVENTS:
        method = f"event_{event}"
        comparison = selection["paired_difference_vs_success_prediction"].get(method)
        if comparison is not None:
            p_values[event] = comparison["p_one_sided"]
            intervals[event] = tuple(comparison["source_cluster_ci95"])
        elif eligibility[event]['eligible']:
            eligibility[event].update(eligible=False, status='not_tested_insufficient_source_groups')
    draws_by_event = {event: selection["paired_difference_vs_success_prediction"][f"event_{event}"]["bootstrap_draws"]
                      for event in EVENTS if f"event_{event}" in selection["paired_difference_vs_success_prediction"]}
    event_metrics["holm"] = eligible_holm_stepdown(p_values, intervals, eligibility,
                                                    bootstrap_draws=draws_by_event)
    event_metrics["holm"]["status"] = "tested" if event_metrics["holm"]["family"] else "not_tested_no_eligible_events"
    event_metrics['holm']['target'] = 'event selection minus direct success prediction, on eligible starts; not a forecast-accuracy test'
    for item in selection['paired_difference_vs_success_prediction'].values():
        item.pop('bootstrap_draws')
    event_metrics["coverage"] = {"states_expected": len(state_matrices["E_contact"]),
                                  "states_covered": len(state_matrices["E_contact"]),
                                  "states_uncovered": 0,
                                  "source_groups": len({key[0] for key in eval_rows}),
                                  "candidate_units": len(eval_rows),
                                  "repeat_labels": len(success_labels)}
    return {"event_prediction": event_metrics,
            "success_prediction": {"n_repeat_labels": len(success_labels), "brier": _source_mean(success_groups, np.square(np.subtract(success_probs, success_labels))),
                                    "log_loss": _source_mean(success_groups, [-np.log(np.clip(p if y else 1-p, 1e-12, 1)) for p, y in zip(success_probs, success_labels)]), "auroc": auroc(success_probs, success_labels),
                                    "calibration_bins": calibration_bins(success_probs, success_labels),
                                    "brier_source_cluster_ci95": _cluster_interval(
                                        success_groups, [(float(predicted) - float(label)) ** 2
                                                         for predicted, label in zip(success_probs, success_labels)]),
                                    "log_loss_source_cluster_ci95": _cluster_interval(
                                        success_groups, [-(float(label) * np.log(np.clip(predicted, 1e-12, 1 - 1e-12)) +
                                                          (1 - float(label)) * np.log(1 - np.clip(predicted, 1e-12, 1 - 1e-12)))
                                                         for predicted, label in zip(success_probs, success_labels)])},
            "reliability_prediction": {"n_candidates": len(reliability_targets),
                                       "variance_mae": _source_mean(reliability_groups, np.abs(np.subtract(reliability_preds, reliability_targets))),
                                       "bernoulli_from_success_mse": _source_mean(reliability_groups, [(prediction_map[key]['success_probability']*(1-prediction_map[key]['success_probability'])-target)**2 for key,target in zip(eval_rows,reliability_targets)]),
                                       "bernoulli_from_success_mse_source_cluster_ci95": np.quantile(plug_draws,[.025,.975]).tolist(),
                                       "variance_mse": _source_mean(reliability_groups, np.square(np.subtract(reliability_preds, reliability_targets))),
                                       "source_groups": len(set(reliability_groups)),
                                       "source_cluster_ci95": np.quantile(cluster_bootstrap(
                                           reliability_groups,
                                           (np.asarray(reliability_preds)-np.asarray(reliability_targets))**2,
                                           np.mean), [.025, .975]).tolist()},
            "reliability_selection": reliability_selection,
            "ab_event_difference": pair_difference_metrics(eval_rows, prediction_map), "selection": selection}


def _by_state(grouped: dict) -> dict:
    states = defaultdict(list)
    for key, values in grouped.items(): states[(key[0], key[1])].append((key, values))
    return dict(states)


def pair_difference_metrics(eval_rows: dict, prediction_map: dict, *, probability_threshold: float = .10,
                            hold_threshold: float = 3.0) -> dict:
    result = {}
    for event in (*EVENTS,'success'):
        correct = total = 0
        classes = ("A_higher", "B_higher", "no_clear_difference")
        counts = {"A_higher": 0, "B_higher": 0, "no_clear_difference": 0}
        confusion = {predicted: {actual: 0 for actual in classes} for predicted in classes}
        threshold = hold_threshold if event == "E_hold" else probability_threshold
        scores, source_ids = [], []
        for members in _by_state(eval_rows).values():
            by_slot = {outcomes[0].candidate_slot: (key, outcomes) for key, outcomes in members}
            if 0 not in by_slot or 1 not in by_slot:
                raise ContractError("A/B prediction comparison requires slots 0 and 1")
            (left_key, left_rows), (right_key, right_rows) = by_slot[0], by_slot[1]
            if not _eligible_start(left_rows[0], event):
                continue
            def values(key,rows):
                if event=='success': return prediction_map[key]['success_probability'], np.mean([row.success for row in rows])
                return prediction_map[key]['event_prediction'][event], np.mean([row.events[event] for row in rows])
            left_pred,left_truth=values(left_key,left_rows); right_pred,right_truth=values(right_key,right_rows)
            direction = EVENT_DIRECTIONS.get(event,1)
            pred_delta, truth_delta = left_pred-right_pred, left_truth-right_truth
            predicted = "A_higher" if pred_delta > threshold else ("B_higher" if pred_delta < -threshold else "no_clear_difference")
            actual = "A_higher" if truth_delta > threshold else ("B_higher" if truth_delta < -threshold else "no_clear_difference")
            counts[predicted] += 1; confusion[predicted][actual] += 1
            correct += int(predicted == actual); total += 1
            source_ids.append(left_key[0]); scores.append(float(predicted == actual))
        result[event] = {"pairs": total, "accuracy": _source_mean(source_ids, scores),
                         'source_groups': len(set(source_ids)), 'source_cluster_ci95': _cluster_interval(source_ids, scores) if len(set(source_ids)) >= 2 else None,
                         "predicted_counts": counts, "confusion_matrix_predicted_by_actual": confusion,
                         "no_difference_precision": (confusion["no_clear_difference"]["no_clear_difference"] /
                                                     counts["no_clear_difference"] if counts["no_clear_difference"] else None),
                         "no_difference_recall": (confusion["no_clear_difference"]["no_clear_difference"] /
                                                  sum(confusion[predicted]["no_clear_difference"] for predicted in classes)
                                                  if sum(confusion[predicted]["no_clear_difference"] for predicted in classes) else None),
                         "threshold": threshold, "A_slot": 0, "B_slot": 1,
                         "event_direction": "A_higher/B_higher report raw event values",
                         "preference_direction": "higher is favorable" if direction == 1 else "lower is favorable"}
    return result


def selection_comparison(rows: list[Record], prediction_map: dict, *, evaluation_repeats: set[int],
                         selection_repeats: set[int] | None = None) -> dict:
    eval_rows = _rows_by_candidate(rows, evaluation_repeats)
    selected_rows = _rows_by_candidate(rows, selection_repeats or set())
    _assert_full_candidate_coverage(set(eval_rows), set(prediction_map), "selection prediction")
    if selection_repeats:
        _assert_full_candidate_coverage(set(eval_rows), set(selected_rows), "selection repeat")
        for key, outcomes in selected_rows.items():
            if {row.repeat_id for row in outcomes} != selection_repeats:
                raise ContractError(f"selection repeat coverage mismatch for {key}")
    for key, outcomes in eval_rows.items():
        if {row.repeat_id for row in outcomes} != evaluation_repeats:
            raise ContractError(f"evaluation repeat coverage mismatch for {key}")
    states = _by_state(eval_rows)
    state_strata = {}
    for state, members in states.items():
        representative = members[0][1][0]
        state_strata[state] = (representative.task,
                               representative.initial_conditions["start_contact"],
                               representative.initial_conditions["start_lifted"])
    method_scores = {f"event_{event}": lambda p, event=event: EVENT_DIRECTIONS[event]*p["event_prediction"][event] for event in EVENTS}
    method_scores.update({"success_prediction": lambda p: p["success_probability"],
                          "reliability_prediction": lambda p: -p["repeat_variance_prediction"]})
    names = list(method_scores) + ["random", "native", "oracle"]
    if selection_repeats: names += ["direct_success_labels", "empirical_reliability"]
    values = {name: [] for name in names}; clusters = {name: [] for name in names}
    for state, members in states.items():
        actual = {key: float(np.mean([row.success for row in outcome])) for key, outcome in members}
        if len(members) < 2: raise ContractError(f"selection requires >=2 candidates in {state}")
        baseline = float(np.mean(list(actual.values())))
        def add_expected(name, selected_keys):
            gain = float(np.mean([actual[key] for key in selected_keys]))-baseline
            values[name].append(gain); clusters[name].append(state[0])
        for name, scorer in method_scores.items():
            scores = {key: scorer(prediction_map[key]) for key, _ in members}
            best = max(scores.values())
            tied = [key for key, score in scores.items() if np.isclose(score, best, rtol=0, atol=1e-12)]
            add_expected(name, tied)
        ordered = sorted((key for key, _ in members), key=lambda key: key_slot(key, members))
        add_expected("random", ordered)
        add_expected("native", [next(key for key in ordered
                                      if key_slot(key, members) == native_slot(state[0], state[1]))])
        best_actual = max(actual.values())
        add_expected("oracle", [key for key in ordered if actual[key] == best_actual])
        if selection_repeats:
            selection_success = {key: float(np.mean([row.success for row in selected_rows[key]])) for key in ordered}
            selection_variance = {key: float(np.var([row.success for row in selected_rows[key]], ddof=0)) for key in ordered}
            best_success = max(selection_success.values())
            lowest_variance = min(selection_variance.values())
            add_expected("direct_success_labels", [key for key in ordered if selection_success[key] == best_success])
            add_expected("empirical_reliability", [key for key in ordered if selection_variance[key] == lowest_variance])
    result = {}
    source_values = {}
    state_gains = {}
    for name in names:
        by_source = defaultdict(list)
        for source, value in zip(clusters[name], values[name]): by_source[source].append(value)
        source_values[name] = {source: float(np.mean(items)) for source, items in by_source.items()}
        state_gains[name] = dict(zip(states.keys(), values[name]))
        source_names = sorted(source_values[name])
        if len(source_names)<2:
            result[name]={'status':'not_tested_insufficient_sources','source_groups':len(source_names),'states_used':len(values[name])}
            continue
        cluster_means = np.asarray([source_values[name][source] for source in source_names])
        draws = cluster_bootstrap(source_names, cluster_means, np.mean)
        result[name] = {"states_used": len(values[name]), "states_expected": len(states),
                        "source_groups": len(source_names), "mean_gain": float(cluster_means.mean()),
                        "source_cluster_ci95": np.quantile(draws, [.025, .975]).tolist(), "values": values[name],
                        "state_internal_gains": [{"source_group": state[0], "state_id": state[1],
                                                   "gain": state_gains[name][state]}
                                                  for state in states]}
    stratified = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for name in names:
        for state, gain in state_gains[name].items():
            task, start_contact, start_lifted = state_strata[state]
            stratum = f"task={task}|start_contact={start_contact}|start_lifted={start_lifted}"
            stratified[stratum][name][state[0]].append(gain)
    result["paired_comparisons"] = {}
    for comparator in ("random", "native", "success_prediction"):
        comparisons = {}
        for method in method_scores:
            common_states = [state for state, members in states.items()
                             if _eligible_start(members[0][1][0], method.removeprefix("event_"))]
            by_source = defaultdict(list)
            for state in common_states:
                by_source[state[0]].append(state_gains[method][state] - state_gains[comparator][state])
            source_names = sorted(by_source)
            if len(source_names) < 2:
                comparisons[method] = {"source_groups": len(source_names), "status": "not_tested_insufficient_sources"}
                continue
            differences = np.asarray([np.mean(by_source[source]) for source in source_names], dtype=float)
            draws = cluster_bootstrap(source_names, differences, np.mean)
            comparisons[method] = {"source_groups": len(source_names),
                                   "mean_difference": float(differences.mean()),
                                   "source_cluster_ci95": np.quantile(draws, [.025, .975]).tolist()}
        result["paired_comparisons"][comparator] = comparisons
    result["state_stratified"] = {}
    for stratum, method_results in stratified.items():
        result["state_stratified"][stratum] = {}
        for name, source_results in method_results.items():
            source_means = {source: float(np.mean(items)) for source, items in source_results.items()}
            source_names = sorted(source_means)
            source_values_for_stratum = [source_means[source] for source in source_names]
            interval = (np.quantile(cluster_bootstrap(source_names, np.asarray(source_values_for_stratum), np.mean),
                                    [.025, .975]).tolist() if len(source_names) >= 2 else None)
            result["state_stratified"][stratum][name] = {
                "states_used": sum(len(items) for items in source_results.values()),
                "source_groups": len(source_names),
                "source_weighted_mean_gain": float(np.mean(source_values_for_stratum)),
                "source_cluster_ci95": interval,
            }
    paired = {}
    for name in names:
        if name == "oracle":
            continue
        common = sorted(set(source_values[name]) & set(source_values["random"]))
        if len(common)<2:
            paired[name]={'comparator':'random','source_groups':len(common),'status':'not_tested_insufficient_sources'}
            continue
        differences = np.asarray([source_values[name][source] - source_values["random"][source]
                                  for source in common], float)
        draws = cluster_bootstrap(common, differences, np.mean)
        paired[name] = {"comparator": "random", "source_groups": len(common),
                        "mean_difference": float(differences.mean()),
                        "source_cluster_ci95": np.quantile(draws, [.025, .975]).tolist()}
    result["paired_difference_vs_random"] = paired
    paired_success = {}
    for name in method_scores:
        common_states = [state for state, members in states.items()
                         if _eligible_start(members[0][1][0], name.removeprefix('event_'))]
        differences_by_source = defaultdict(list)
        for state in common_states:
            differences_by_source[state[0]].append(state_gains[name][state] - state_gains["success_prediction"][state])
        source_names = sorted(differences_by_source)
        if len(source_names) < 2:
            continue
        differences = np.asarray([float(np.mean(differences_by_source[source])) for source in source_names])
        draws = cluster_bootstrap(source_names, differences, np.mean)
        paired_success[name] = {"comparator": "success_prediction", "source_groups": len(source_names),
                                "mean_difference": float(differences.mean()),
                                "p_one_sided": bootstrap_one_sided_pvalue(draws),
                                "p_method": "source_cluster_bootstrap_fraction_le_zero",
                                "source_cluster_ci95": np.quantile(draws, [.025, .975]).tolist(),
                                "bootstrap_draws": draws.tolist()}
    result["paired_difference_vs_success_prediction"] = paired_success
    matched = {}
    for event in EVENTS:
        name = 'event_'+event
        subset = [state for state,members in states.items() if _eligible_start(members[0][1][0],event)]
        common_groups = [state[0] for state in subset]; matched[event]={}
        for competitor in ('random','native','success_prediction'):
            differences = [state_gains[name][state]-state_gains[competitor][state] for state in subset]
            matched[event][competitor] = {'states':len(subset),'source_groups':len(set(common_groups)),
                'difference':_source_mean(common_groups,differences),'ci95':_cluster_interval(common_groups,differences) if len(set(common_groups))>=2 else None}
    result['matched_start_comparisons']=matched
    return result


def key_slot(key, members):
    for candidate_key, rows in members:
        if candidate_key == key: return rows[0].candidate_slot
    raise ContractError("candidate slot missing")


def reliability_selection_comparison(rows: list[Record], prediction_map: dict, *,
                                     evaluation_repeats: set[int],
                                     selection_repeats: set[int] | None = None) -> dict:
    eval_rows = _rows_by_candidate(rows, evaluation_repeats)
    selected_rows = _rows_by_candidate(rows, selection_repeats or set())
    if len(evaluation_repeats) < 2:
        raise ContractError("reliability selection requires at least two evaluation repeats")
    if selection_repeats:
        if len(selection_repeats) < 2:
            raise ContractError("empirical reliability selection requires at least two selection repeats")
        if selection_repeats & evaluation_repeats:
            raise ContractError("reliability selection/evaluation repeats overlap")
        _assert_full_candidate_coverage(set(eval_rows), set(selected_rows), "reliability selection repeats")
        if any({row.repeat_id for row in values} != selection_repeats for values in selected_rows.values()):
            raise ContractError("reliability selection repeat coverage mismatch")
    states = _by_state(eval_rows)
    methods = ["reliability_prediction", "success_prediction", "bernoulli_from_success", "random", "native", "oracle_reliability"]
    if selection_repeats:
        methods.append("empirical_reliability_selection")
    gains = {method: [] for method in methods}; groups = {method: [] for method in methods}
    chosen_success = {method: [] for method in methods}
    for state, members in states.items():
        variance = {key: binary_variance_target(row.success for row in outcomes)
                    for key, outcomes in members}
        baseline = float(np.mean(list(variance.values())))
        choices = {}
        predicted = {key: prediction_map[key]["repeat_variance_prediction"] for key, _ in members}
        lowest = min(predicted.values()); choices["reliability_prediction"] = [key for key, value in predicted.items() if value == lowest]
        success = {key: prediction_map[key]["success_probability"] for key, _ in members}
        highest = max(success.values()); choices["success_prediction"] = [key for key, value in success.items() if value == highest]
        plug_in = {key: value * (1 - value) for key, value in success.items()}
        choices['bernoulli_from_success'] = [key for key, value in plug_in.items() if np.isclose(value, min(plug_in.values()), rtol=0, atol=1e-12)]
        ordered = sorted((key for key, _ in members), key=lambda key: key_slot(key, members))
        choices["random"] = ordered
        choices["native"] = [next(key for key in ordered
                                  if key_slot(key, members) == native_slot(state[0], state[1]))]
        best_variance = min(variance.values()); choices["oracle_reliability"] = [key for key, value in variance.items() if value == best_variance]
        if selection_repeats:
            selection_variance = {key: binary_variance_target(row.success for row in selected_rows[key])
                                  for key in ordered}
            best = min(selection_variance.values())
            choices["empirical_reliability_selection"] = [key for key, value in selection_variance.items() if value == best]
        for method, tied in choices.items():
            gains[method].append(baseline - float(np.mean([variance[key] for key in tied])))
            groups[method].append(state[0])
            chosen_success[method].append(float(np.mean([np.mean([row.success for row in eval_rows[key]]) for key in tied])))
    result = {}
    for method in methods:
        by_source = defaultdict(list)
        for source, gain in zip(groups[method], gains[method]):
            by_source[source].append(gain)
        source_gains = {source: float(np.mean(items)) for source, items in by_source.items()}
        source_names = sorted(source_gains)
        if len(source_names)<2:
            result[method]={'status':'not_tested_insufficient_sources','source_groups':len(source_names),'states_used':len(gains[method])}
            continue
        draws = cluster_bootstrap(source_names, np.asarray([source_gains[source] for source in source_names]), np.mean)
        result[method] = {"states_used": len(gains[method]), "source_groups": len(source_names),
                          "mean_variance_reduction": float(np.mean(list(source_gains.values()))),
                          'chosen_success_rate': _source_mean(groups[method], chosen_success[method]),
                          "source_cluster_ci95": np.quantile(draws, [.025, .975]).tolist(),
                          "values": gains[method], "oracle_upper_bound": method == "oracle_reliability"}
    return result


def compare_generation_methods(outcomes: dict[str, list[dict]]) -> dict:
    if not outcomes: raise ContractError("no generated methods")
    required_methods = {"event_repair", "blind_offset", "random_edit", "native", "unchanged"}
    if set(outcomes) != required_methods:
        raise ContractError(f"generation methods must exactly match {sorted(required_methods)}")
    coverage = {method: {(row["source_group"], row["state_id"]) for row in rows} for method, rows in outcomes.items()}
    reference_method = next(iter(coverage))
    if any(cells != coverage[reference_method] for cells in coverage.values()):
        raise ContractError("generation methods do not share source/state coverage")
    repeat_coverage = {method: {(row["source_group"], row["state_id"], row.get("repeat_id")) for row in rows}
                       for method, rows in outcomes.items()}
    if any(cells != repeat_coverage[reference_method] for cells in repeat_coverage.values()):
        raise ContractError("generation methods do not share repeated outcome coverage")
    result = {}
    candidate_success = {}
    for method, rows in outcomes.items():
        if not rows or any(type(row.get("success")) is not bool for row in rows):
            raise ContractError("invalid generation outcomes")
        by_cell = defaultdict(list)
        for row in rows:
            by_cell[(row["source_group"], row["state_id"])].append(int(row["success"]))
        if any(len(values) != len({row.get("repeat_id") for row in rows
                                   if (row["source_group"], row["state_id"]) == cell})
               for cell, values in by_cell.items()):
            raise ContractError("duplicate generation outcome repeats")
        by_source = defaultdict(list)
        for cell, values in by_cell.items():
            by_source[cell[0]].append(float(np.mean(values)))
        groups = sorted(by_source)
        values = np.asarray([float(np.mean(by_source[group])) for group in groups])
        draws = cluster_bootstrap(groups, values, np.mean)
        candidate_success[method] = {cell: float(np.mean(values)) for cell, values in by_cell.items()}
        result[method] = {"n_source_state_cells": len(by_cell), "source_groups": len(groups),
                          "mean_success": float(values.mean()),
                          "source_cluster_ci95": np.quantile(draws, [.025, .975]).tolist()}
    paired = {}
    for comparator in sorted(required_methods):
        comparisons = {}
        for method in sorted(required_methods - {comparator}):
            cells = sorted(set(candidate_success[method]) & set(candidate_success[comparator]))
            grouped = defaultdict(list)
            for source, state in cells:
                grouped[source].append(candidate_success[method][(source, state)] -
                                       candidate_success[comparator][(source, state)])
            groups = sorted(grouped)
            if len(groups)<2:
                comparisons[method]={'comparator':comparator,'source_groups':len(groups),'status':'not_tested_insufficient_sources'}
                continue
            differences = np.asarray([float(np.mean(grouped[group])) for group in groups])
            draws = cluster_bootstrap(groups, differences, np.mean)
            comparisons[method] = {"comparator": comparator, "source_groups": len(groups),
                                   "mean_success_difference": float(differences.mean()),
                                   "source_cluster_ci95": np.quantile(draws, [.025, .975]).tolist()}
        paired[comparator] = comparisons
    result["paired_comparisons"] = paired
    return result


def load_generation_outcomes(rows: list[dict], candidates: list[dict], *, repeat_ids: set[int],
                            expected_source_states: set[tuple[str, str]] | None = None,
                            available_repeat_ids: set[int] | None = None) -> dict[str, list[dict]]:
    if not repeat_ids: raise ContractError("generation evaluation repeats required")
    known = {row["candidate_id"]: row for row in candidates}
    if len(known) != len(candidates): raise ContractError("duplicate frozen generated candidate")
    allowed_methods = {"event_repair", "blind_offset", "random_edit", "native", "unchanged"}
    frozen_cells = [(candidate.get("method"), candidate.get("source_group"), candidate.get("state_id"))
                    for candidate in candidates]
    if len(set(frozen_cells)) != len(frozen_cells):
        raise ContractError("duplicate frozen method/source/state candidate")
    if {candidate.get("method") for candidate in candidates} != allowed_methods:
        raise ContractError("frozen candidates do not cover all generation methods")
    for candidate in candidates:
        if candidate.get("method") not in allowed_methods:
            raise ContractError("unknown frozen candidate method")
        action = np.asarray(candidate.get("action"), dtype=float)
        if action.shape != (16, 7) or not np.isfinite(action).all() or np.any(action < -1) or np.any(action > 1):
            raise ContractError("frozen candidate action invalid")
        if candidate.get("action_sha256") != sha256(action.tolist()):
            raise ContractError("frozen candidate action hash mismatch")
        edits = candidate.get("edits")
        if not isinstance(edits, list) or len(edits) != candidate.get("changed_elements"):
            raise ContractError("frozen candidate edit provenance mismatch")
        dimensions = sorted({edit.get("dimension") for edit in edits})
        if dimensions != candidate.get("changed_dimensions"):
            raise ContractError("frozen candidate changed-dimension provenance mismatch")
        if candidate.get("record_sha256") != sha256({key: value for key, value in candidate.items() if key != "record_sha256"}):
            raise ContractError("frozen candidate record hash mismatch")
        if candidate.get("prediction_only") is not True or not candidate.get("provenance", {}).get("prediction_record_sha256"):
            raise ContractError("candidate provenance is not prediction-only")
    permitted_repeats = repeat_ids if available_repeat_ids is None else available_repeat_ids
    if not repeat_ids <= permitted_repeats:
        raise ContractError("requested generation repeats are outside the declared study grid")
    methods = defaultdict(list); seen = set(); seen_selected = set()
    for row in rows:
        required = {"generated_candidate_id", "source_group", "state_id", "repeat_id", "success", "observed_at_ns"}
        if set(row) != required: raise ContractError("invalid generated outcome fields")
        key = (row["generated_candidate_id"], row["repeat_id"])
        if key in seen: raise ContractError(f"duplicate generated outcome: {key}")
        seen.add(key)
        if (type(row["repeat_id"]) is not int or type(row["success"]) is not bool or
                type(row["observed_at_ns"]) is not int or row["observed_at_ns"] < 1):
            raise ContractError("invalid generated outcome type")
        if row["repeat_id"] not in permitted_repeats:
            raise ContractError("generated outcome repeat is outside the declared study grid")
        candidate = known.get(row["generated_candidate_id"])
        if not candidate or candidate["source_group"] != row["source_group"] or candidate["state_id"] != row["state_id"]:
            raise ContractError("generated outcome does not match frozen provenance")
        if row["repeat_id"] in repeat_ids:
            seen_selected.add(key)
            methods[candidate["method"]].append({"source_group": row["source_group"], "state_id": row["state_id"],
                                                  "repeat_id": row["repeat_id"],
                                                  "success": row["success"]})
    if expected_source_states is not None:
        observed_source_states = {(candidate["source_group"], candidate["state_id"]) for candidate in candidates}
        if observed_source_states != expected_source_states:
            raise ContractError("frozen generated candidate source/state coverage mismatch")
    method_coverage = {method: {(source, state) for candidate_method, source, state in frozen_cells
                                if candidate_method == method} for method in allowed_methods}
    if len({frozenset(cells) for cells in method_coverage.values()}) != 1:
        raise ContractError("frozen generation methods do not share source/state coverage")
    expected = {(row["candidate_id"], repeat) for row in candidates for repeat in permitted_repeats}
    if seen != expected:
        raise ContractError("generated outcome repeat grid incomplete or extra")
    expected_selected = {(row["candidate_id"], repeat) for row in candidates for repeat in repeat_ids}
    if seen_selected != expected_selected:
        raise ContractError("generated scoring repeat grid incomplete")
    return dict(methods)
