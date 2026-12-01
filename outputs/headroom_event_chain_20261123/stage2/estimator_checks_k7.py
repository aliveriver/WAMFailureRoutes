"""Run the four §9 estimator checks on independent 30 × 7 × 8 simulations."""
import argparse
import time
from pathlib import Path
from statistics import NormalDist

import numpy as np

from common import read_json, write_json
from run_analysis_offsets import A, EV, G, R, compare_native, layer_tables, offset_gate, paired_table, screen_design

N_STATES, KC, K = 30, 7, 8
N_REPLICATES = 2000
TRUTH_COLUMNS = 1_000_000
STATES = [f"synthetic_{number:02d}" for number in range(N_STATES)]


def design_from(array_by_label, *, started=()):
    n_states, candidates, repeats = array_by_label["success"].shape
    states = STATES[:n_states]
    design = {"meta": {}, "layers": dict.fromkeys(states, "M"), "protocol_order": {"M": states},
              "start": {}, "r0": None, "columns_N": repeats, "strict_grid": True,
              "root": "independent synthetic trajectories", "columns": {label: {} for label in A.LABELS}}
    design.update({f"in_block_{label}": {} for label in A.EVENTS})
    for number, state in enumerate(states):
        design["meta"][state] = {"source_group": f"source_{number % 20}", "decision_step": (0, 16, 32, 48, 64)[number % 5],
                                  "partition": ("fit", "development")[number % 2], "n_candidates": candidates}
        design["start"][state] = {"start_contact": False, "start_lifted": number in started}
        for label, array in array_by_label.items():
            for slot in range(candidates):
                for repetition in range(repeats):
                    design["columns"][label][state, slot, repetition + 1] = float(array[number, slot, repetition])
                if label in A.EVENTS:
                    design[f"in_block_{label}"][state, slot] = float((slot + number + A.EVENTS.index(label)) % 3 == 0)
    return design


def flow_draw(candidates, seed):
    rng = np.random.default_rng(seed)
    latent = (np.linspace(-1.5, 1.5, candidates)[None, :, None] + rng.normal(0, .5, (N_STATES, 1, K))
              + rng.normal(0, .8, (N_STATES, candidates, K)))
    success = latent > .15
    contact = latent + rng.normal(0, .7, latent.shape) > -.1
    lift = latent + rng.normal(0, .55, latent.shape) > .3
    return {"success": success, "E_contact": contact, "E_lift": lift,
            "E_hold": np.where(contact, rng.integers(1, 50, latent.shape), 0),
            "E_drop": np.logical_and(lift, rng.random(latent.shape) < np.linspace(.05, .25, candidates)[None, :, None])}


def flow():
    data = flow_draw(KC, 731)
    design = design_from(data, started=(0, 6))
    table = layer_tables(design, "M")
    verified = {"final": True, "partial": False, "coverage": "M 30/30 synthetic",
                "per_state": {state: {"complete": True} for state in STATES}}
    gate = offset_gate(design, {"candidate_count": KC}, {"M": table}, verified)
    native = design_from(flow_draw(4, 1831), started=(0, 6))
    comparison = compare_native(native, design)
    screen = screen_design(design_from({label: values[:, :, :1] for label, values in data.items()}))
    success = data["success"].astype(float)
    expected_o1 = float((success.max(axis=1) - success.mean(axis=1)).mean())
    independent_ol = []
    for matrix in success:
        for column in range(K):
            training_score = matrix.sum(axis=1) - matrix[:, column]
            independent_ol.append(matrix[training_score == training_score.max(), column].mean() - matrix[:, column].mean())
    checks = {"exact_grid": all(len(values) == N_STATES * KC * K for values in design["columns"].values()),
              "no_synthetic_offset_r0": design["r0"] is None,
              "O1_agrees": np.isclose(expected_o1, table["headroom"]["O1"], rtol=0, atol=1e-14),
              "OL_agrees": np.isclose(np.mean(independent_ol), table["headroom"]["OL"], rtol=0, atol=1e-14),
              "budget_full": all(table[f"budget_a{budget}"]["states_used"] == N_STATES for budget in (1, 2, 4, 7)),
              "split_half_full": table["split_half"]["partitions_enumerated"] == 35 * N_STATES,
              "rank_bootstrap_full": table["paired_rank_intervals"]["n_boot"] == 2000 and
              all(row["states_used"] > 0 for row in table["paired_rank_intervals"]["spearman"].values()),
              "selection_bootstrap_full": all(row["n_boot"] == 2000 and row["n_valid"] == 2000
                                              for row in table["selection_intervals"].values()),
              "all_decision_buckets": sum(row["states"] for row in table["buckets"].values()) == N_STATES,
              "valid_gate": gate["G1_prime"]["lo"] is not None and gate["G2_prime"]["tested"],
              "inblock_validity": all(row["states_used"] > 0 for row in table["inblock_validity"].values()),
              "native_pairing": comparison["comparisons"]["RL_success"]["states_used"] == N_STATES and
              comparison["comparisons"]["RL_success"]["n_valid"] == 2000,
              "screen_descriptive": screen["labels"]["success"]["cells"] == 210 and "G2_prime" not in screen}
    checks = {name: bool(accepted) for name, accepted in checks.items()}
    return {"pass": all(checks.values()), "checks": checks, "analytic_O1": expected_o1,
            "explicit_tie_average_OL": float(np.mean(independent_ol)), "bootstrap": {"n": 2000, "seed": 195}}, design


def monte_carlo_components(values):
    centered = values - values.mean(axis=0)
    candidate = values.mean(axis=1).var(ddof=1)
    residual = centered.var(axis=1, ddof=1).sum() / (KC - 1)
    return candidate, residual


def estimate_many(draw, replicates, seed):
    rng = np.random.default_rng(seed)
    estimates = np.empty((replicates, 2))
    for number in range(replicates):
        total = np.zeros(2)
        for state in range(N_STATES):
            comp = A.state_components(draw(state, K, rng))
            total += ((comp["MS_c"] - comp["MS_r"]) / K, comp["MS_r"])
        estimates[number] = total / N_STATES
    return estimates


def known_answer(composition):
    rng_parameters = np.random.default_rng(10379)
    intercept = rng_parameters.uniform(-.22, .22, N_STATES)
    slopes = rng_parameters.normal(size=(N_STATES, KC))
    slopes /= slopes.std(axis=1, ddof=1, keepdims=True)

    def latent(candidate_scale, continuous):
        def draw(state, columns, rng):
            value = (intercept[state] + candidate_scale * slopes[state, :, None]
                     + rng.normal(0, .4, (1, columns)) + rng.normal(size=(KC, columns)))
            return value if continuous else value > 0
        return draw

    def structure(probability):
        def draw(state, columns, rng):
            k = composition[state]
            p = np.asarray([1.] * k + [probability] * (KC - k))
            return rng.random((KC, columns)) < p[:, None]
        return draw

    groups = [("latent_low_rho", latent(4.6, False)), ("latent_middle_rho", latent(1.52, False)),
              ("latent_high_rho", latent(.43, False)), ("latent_continuous", latent(1., True))]
    groups.extend((f"structural_p_b_{probability}", structure(probability)) for probability in (.1, .3, .5))
    critical = NormalDist().inv_cdf(1 - .01 / (2 * (2 * len(groups))))
    output = {}
    for number, (name, draw) in enumerate(groups):
        truth_rng = np.random.default_rng(7011 + number)
        truth = np.asarray([monte_carlo_components(draw(state, TRUTH_COLUMNS, truth_rng))
                            for state in range(N_STATES)]).mean(axis=0)
        truth_rho = float(truth[1] / truth.sum())
        if number < 3 and abs(truth_rho - (.2, .5, .9)[number]) > .025:
            raise ValueError(f"Monte Carlo truth missed its prespecified rho regime for {name}: {truth_rho}")
        attempts = []
        for index, repetitions in enumerate((N_REPLICATES, 2 * N_REPLICATES)):
            estimated = estimate_many(draw, repetitions, 13001 + number + 100 * index)
            se = estimated.std(axis=0, ddof=1) / np.sqrt(repetitions)
            if np.any(se <= 0):
                raise ValueError(f"degenerate Monte Carlo standard error in {name}")
            z = (estimated.mean(axis=0) - truth) / se
            truncated = np.maximum(estimated, 0)
            rho = truncated[:, 1] / truncated.sum(axis=1)
            accepted = bool((np.abs(z) < critical).all())
            attempts.append({"replicates": repetitions, "estimate_c_r": estimated.mean(axis=0).tolist(), "se_c_r": se.tolist(),
                             "z_c_r": z.tolist(), "rho_mean": float(rho.mean()),
                             "rho_bias": float(rho.mean() - truth[1] / truth.sum()), "pass": accepted})
            if accepted:
                break
        output[name] = {"truth_c_r": truth.tolist(), "truth_rho": truth_rho,
                        "attempts": attempts, "pass": attempts[-1]["pass"]}
        print(name, output[name]["truth_rho"], attempts[-1]["z_c_r"], attempts[-1]["pass"], flush=True)
    return {"pass": all(row["pass"] for row in output.values()), "family_size": len(groups) * 2, "family_alpha": .01,
            "z_critical": critical, "truth_columns_per_state": TRUTH_COLUMNS, "groups": output,
            "native_M_k_composition_for_synthetic_probabilities_only": composition,
            "truth_definition": "sample variance of candidate means; trace covariance of column-centered outcomes divided by K_c - 1"}


def heterogeneous():
    rng = np.random.default_rng(31337)
    shape = (N_REPLICATES, N_STATES, KC, K)
    p = np.ones((N_STATES, KC, 1))
    p[:15, -1] = .10
    p[15:, -1] = .80
    event_probability = p.copy()
    event_probability[15:, -1] = .99
    conditional = np.zeros_like(p)
    np.divide(event_probability - p, 1 - p, out=conditional, where=p < 1)
    successes = rng.random(shape) < p
    event = np.logical_or(successes, np.logical_and(~successes, rng.random(shape) < conditional))
    counterexamples = int(np.count_nonzero(np.logical_and(successes, ~event)))
    paired, deltas = [], []
    gate_rejected = qualifying = composition_reasons = 0
    for success, contact in zip(successes, event):
        design = design_from({"success": success, "E_contact": contact})
        delta = A.rho_delta(design, "M", "E_contact", STATES)
        within = A.delta_rho_within(design, "M", "E_contact", STATES)["delta_rho_within"]
        point = delta["delta_rho"]
        if point is None or within is None:
            raise ValueError("heterogeneous design yielded an undefined pooled or within-state difference")
        deltas.append(point)
        paired.append(within)
        if point < .10 or within <= 0:
            gate_rejected += 1
        if point >= .10 and within <= 0:
            qualifying += 1
            reason = G.reasons("E_contact", point, within, delta["success_rho"], True, None, None, counterexamples)
            composition_reasons += int(reason["primary_index"] == 3 or G.REASON_3 in reason["notes"])
    expectation = float(np.mean(deltas))
    nonpositive = float(np.mean(np.asarray(paired) <= 0))
    return {"pass": bool(expectation >= .10 and nonpositive >= .95 and gate_rejected >= .95 * N_REPLICATES
                         and qualifying > 0 and qualifying == composition_reasons and counterexamples == 0),
            "replicates": N_REPLICATES, "mean_pooled_delta": expectation, "share_within_nonpositive": nonpositive,
            "definitely_rejected_without_needing_an_interval": gate_rejected,
            "qualifying_replicates": qualifying, "actual_composition_reasons": composition_reasons,
            "success_without_necessary_event": counterexamples, "joint_generation": "boolean logical_and and logical_or"}


def pairing_boundary():
    success = np.tile(np.arange(KC)[None, :, None] > 2, (12, 1, K))
    success[:2] = np.indices((2, KC, K)).sum(axis=0) % 2 == 0
    lift = np.roll(success, shift=1, axis=1)
    hold = lift.astype(int) * 23
    design = design_from({"success": success, "E_contact": lift, "E_lift": lift, "E_hold": hold,
                          "E_drop": np.logical_and(lift, success)}, started=(0, 1))
    selected = STATES[:12]
    paired = paired_table(design, "M", selected)
    expected = A.pooled_components(design, "M", "success", selected[2:])["rho"]
    unpaired = A.pooled_components(design, "M", "success", selected)["rho"]

    def onset(first):
        contacts = np.zeros((24, 2), dtype=bool)
        contacts[first:first + 3] = True
        trace = EV.Trace(contacts, np.full(24, .9), np.ones(23),
                         {"steps": 23, "decision_step": 16, "termination": "horizon"})
        event = EV.compute(trace, .9)
        return event["E_contact_onset"], event["in_block_E_contact"]

    checkerboard = np.indices((KC, K)).sum(axis=0) % 2
    constant = np.ones((1, KC, K))
    flat = design_from({label: constant for label in A.LABELS})
    flat_stats = A.pooled_components(flat, "M", "success")
    negative = A.state_components(checkerboard)
    zero = G.summarise({"event": np.ones(2000)})["event"]["p_le_zero"]
    alpha = A.holm(list(A.EVENTS))
    one_missing = design["columns"]["E_lift"].pop((selected[2], 0, 1))
    refused_missing = False
    try:
        paired_table(design, "M", selected)
    except ValueError as error:
        refused_missing = selected[2] in str(error) and "E_lift" in str(error)
    design["columns"]["E_lift"][selected[2], 0, 1] = one_missing
    checks = {"paired_success_changed": paired["E_lift"]["rho_success_paired"] == expected and expected != unpaired,
              "true_grid_and_effective": paired["E_lift"]["grid_states"] == 10 and paired["E_lift"]["effective_states"] == 10,
              "hold_is_positive_fraction": paired["E_hold"]["base_rate"] == float((hold > 0).mean()),
              "first_action_onset": onset(1) == (1, 1), "start_already_true": onset(0) == (0, 1),
              "onsets_at_16_and_17": onset(16) == (16, 1) and onset(17) == (17, 0),
              "pool_truncation": negative["MS_c"] < negative["MS_r"] and negative["sigma2_c"] == 0,
              "flat_no_variation": flat_stats["no_variation"] and flat_stats["rho"] is None,
              "holm_zero_p_floor": zero == 1 / 2001 and alpha[A.EVENTS[0]] == .0125 and alpha[A.EVENTS[-1]] == .05,
              "joint_lift_drop_boolean": paired["E_drop"]["base_rate_joint_lift"] == float(np.logical_and(lift, success).mean()),
              "missing_cell_refused": refused_missing}
    checks = {name: bool(accepted) for name, accepted in checks.items()}
    return {"pass": all(checks.values()), "checks": checks, "rho_success_full": unpaired, "rho_success_paired": expected,
            "grid_states": paired["E_lift"]["grid_states"], "effective_states": paired["E_lift"]["effective_states"],
            "holm_zero_p": zero}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native-protocol", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    start = time.monotonic()
    protocol = read_json(args.native_protocol)
    composition = [row["k"] for row in protocol["details"]["M"][:N_STATES]]
    if len(composition) != N_STATES or not all(value in (1, 2, 3) for value in composition):
        raise ValueError("wrong native M composition")
    flow_result, design = flow()
    print("flow", flow_result["pass"], flush=True)
    permutation = R.permutation_reference(design, "M", STATES[:10], repeats=2000)
    print("permutation", permutation["z_vs_zero"], permutation["z_observed_vs_null"], permutation["pass"], flush=True)
    boundary = pairing_boundary()
    print("pairing/boundary", boundary, flush=True)
    truth = known_answer(composition)
    truth["heterogeneous"] = heterogeneous()
    truth["pass"] = truth["pass"] and truth["heterogeneous"]["pass"]
    checks = {"flow": flow_result, "known_answer": truth, "permutation": permutation, "pairing_boundary": boundary}
    accepted = all(row["pass"] for row in checks.values())
    write_json(args.out, {"pass": accepted, "candidate_count": KC, "repetitions": K, "states": N_STATES,
                          "independent_synthetic_outcomes": True, "checks": checks, "wall_seconds": time.monotonic() - start})
    print("K_c=7 checks", {name: row["pass"] for name, row in checks.items()}, flush=True)
    return 0 if accepted else 2


if __name__ == "__main__":
    raise SystemExit(main())
