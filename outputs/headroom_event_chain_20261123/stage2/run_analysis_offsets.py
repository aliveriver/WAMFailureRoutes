"""Analyze verified offset continuations using the frozen Stage 1 estimators."""
import argparse
from pathlib import Path

import numpy as np

from common import add_stage1, frozen_inputs, read_json, sha, write_json
from generate_offset_manifest import native_index, native_runs
from validate_stage2_complete import coverage, inventory, manifest_rows, phase_sets, require_cells, temporary_output, verify_native

add_stage1()
import analysis as A
import events as EV
import gate as G
import run_analysis as R

LABELS = A.LABELS


def build_design(chain, manifest, index, paths, layers, columns, *, native=False):
    _, raw = native_index(chain)
    native_files = native_runs(chain, raw) if native else None
    heights = read_json(chain / "stage0/events/initial_heights.json")["heights"]
    n_candidates = 4 if native else 7
    subset = {layer: list(states) for layer, states in layers.items()}
    design = {"meta": {}, "layers": {}, "protocol_order": subset, "start": {}, "r0": None,
              "columns": {label: {} for label in LABELS}, "columns_N": columns,
              "strict_grid": True, "root": str(chain)}
    design.update({f"in_block_{label}": {} for label in A.EVENTS})
    for layer, states in subset.items():
        for state in states:
            raw0 = raw[state, 0]
            design["layers"][state] = layer
            design["start"][state] = manifest["r0_start_flags"][state]
            design["meta"][state] = {**{field: raw0[field] for field in ("source_group", "task", "partition", "decision_step")},
                                      "k": sum(raw[state, slot]["success"] for slot in range(4)),
                                      "n_candidates": n_candidates}
            z_initial = heights[raw0["source_group"]]
            for slot in range(n_candidates):
                for repetition in range(1, columns + 1):
                    key = state, slot, repetition
                    if native:
                        path = native_files[key][0]
                    elif slot == 0:
                        path = verify_native(chain, index[key])
                    else:
                        path = paths[key]
                    try:
                        metadata, success, event = R.read_run(path, z_initial)
                        if (metadata["state_id"] != state or metadata["repetition"] != repetition
                                or any(bool(event[field]) != value for field, value in design["start"][state].items())):
                            raise ValueError("inconsistent identity/start flags")
                        design["columns"]["success"][key] = float(success)
                        for label in A.EVENTS:
                            design["columns"][label][key] = float(event[label])
                        if columns == 1:
                            continue
                        trace = EV.load_trace(path)
                        cut = EV.Trace(trace.contacts[:17], trace.pose_z[:17], trace.command[:16],
                                       {**trace.extra, "steps": 16})
                        block = EV.compute(cut, z_initial)
                        for label in A.EVENTS:
                            block_scores = design[f"in_block_{label}"]
                            field = f"in_block_{label}"
                            if repetition == 1:
                                block_scores[state, slot] = float(block[field])
                            elif block_scores[state, slot] != block[field]:
                                raise ValueError(f"non-deterministic physical block event {label}")
                    except (OSError, KeyError, IndexError, TypeError, ValueError) as error:
                        raise ValueError(f"analysis read failed on {key}: {path}: {error}") from error
    expected = {(state, slot, rep) for state in design["meta"] for slot in range(n_candidates) for rep in range(1, columns + 1)}
    for label, table in design["columns"].items():
        if table.keys() != expected or not np.isfinite(list(table.values())).all():
            raise ValueError(f"invalid {label} analysis grid {sorted(table.keys() ^ expected)}: {chain}")
    return design


def rate_values(label, matrix):
    return matrix > 0 if label == "E_hold" else matrix


def differs(matrix):
    return np.any(matrix != matrix[:1, :], axis=0)


def screen_design(design):
    states = design["protocol_order"]["M"]
    if len(states) != 30 or design["columns_N"] != 1 or any(design["meta"][state]["n_candidates"] != 7 for state in states):
        raise ValueError("screening requires exactly 30 states × 7 candidates × r=1")
    labels = {}
    for label in LABELS:
        matrices = [A.state_matrix(design, "M", label, state) for state in states]
        values = rate_values(label, np.stack(matrices))
        different = [state for state, matrix in zip(states, matrices) if bool(differs(matrix)[0])]
        labels[label] = {"positive": int(values.sum()), "cells": 210, "base_rate": float(values.mean()),
                         "offset_only_positive": int(values[:, 1:, :].sum()), "offset_only_cells": 180,
                         "offset_only_base_rate": float(values[:, 1:, :].mean()), "n_diff": len(different),
                         "different_state_ids": different, "states_used": len(states), "states_expected": 30}
    s1 = labels["success"]["n_diff"] < 5
    all_low_diff = all(labels[label]["n_diff"] < 10 for label in A.EVENTS)
    all_outside = all(not 0.02 <= labels[label]["base_rate"] <= 0.98 for label in A.EVENTS)
    return {"status": "screening_stop" if s1 or all_low_diff or all_outside else "screening_pass",
            "scope": "descriptive screen, not G1′/G2′", "labels": labels, "n_succ_diff": labels["success"]["n_diff"],
            "n_event_diff": {label: labels[label]["n_diff"] for label in A.EVENTS}, "S1": s1,
            "S2": all_low_diff or all_outside, "S2_all_counts_below_10": all_low_diff,
            "S2_all_rates_outside": all_outside}


def per_slot(design, layer, states):
    result = []
    count = design["meta"][states[0]]["n_candidates"]
    for slot in range(count):
        cells = [(state, slot, repetition) for state in states for repetition in range(1, design["columns_N"] + 1)]
        success = np.array([design["columns"]["success"][key] for key in cells], dtype=bool)
        events = {label: np.array([design["columns"][label][key] for key in cells]) > 0 for label in A.EVENTS}
        result.append({"slot": slot, "states_used": len(states), "states_expected": len(states), "cells": len(cells),
                       "success_rate": float(success.mean()), "event_rates": {label: float(values.mean()) for label, values in events.items()},
                       "success_without_event": {label: int(np.count_nonzero(success & ~values)) for label, values in events.items()},
                       "success_after_drop": int(np.count_nonzero(success & events["E_drop"]))})
    return result


def paired_states(design, states, label):
    flag = {"E_contact": "start_contact", "E_lift": "start_lifted"}.get(label)
    return [state for state in states if flag is None or not design["start"][state][flag]]


def paired_table(design, layer, states):
    output = {}
    for label in LABELS:
        kept = paired_states(design, states, label)
        comp = A.pooled_components(design, layer, label, kept)
        delta = A.rho_delta(design, layer, label, kept)
        within = A.delta_rho_within(design, layer, label, kept)
        base, joint = G.base_rate_of(label, design, kept)
        effective = G.effective_states(design, layer, label, kept)
        if comp["states_used"] != len(kept):
            raise ValueError(f"paired grid count mismatch {layer}/{label}: {kept}")
        output[label] = {**comp, "states_expected": len(states), "grid_states": len(kept), "state_ids": kept,
                         "effective_states": effective, "excluded": len(states) - len(kept), "base_rate": base,
                         "base_rate_joint_lift": joint, "rho_success_paired": delta["success_rho"], "delta_rho": delta["delta_rho"],
                         "delta_rho_within": within["delta_rho_within"], "within_states": within["states_used"]}
    return output


def layer_tables(design, layer):
    states = A.order_states(design, layer)
    table = R.table(design, layer, formal=True)
    table["rho"] = paired_table(design, layer, states)
    table["buckets"] = R.buckets(design, layer, states, formal=True)
    table["inblock_validity"] = R.inblock_validity(design, layer, states, formal=True)
    table["hold_zero"] = R.hold_zero_profile(design, layer, states, formal=True)
    table["paired_rank_intervals"] = R.paired_rank_intervals(design, layer, states)
    table["selection_intervals"] = R.selection_intervals(design, layer, states)
    table["per_slot"] = per_slot(design, layer, states)
    table["permutation_null"] = R.permutation_reference(design, layer, states[:10])
    if layer == "M":
        table["development_split"] = R.development_split(design, layer)
        leave_out = {}
        for bucket in ("ds0", "ds16", "ds32_64"):
            row = table["buckets"][bucket]
            remaining = [state for state in states if design["meta"][state]["decision_step"] not in row["steps"]]
            comparison = paired_table(design, layer, remaining)
            changes = {}
            for label in A.EVENTS:
                delta, new = table["rho"][label]["delta_rho"], comparison[label]["delta_rho"]
                changes[label] = {"delta_rho": new, "states_used": comparison[label]["states_used"],
                                  "states_expected": len(states), "sensitive": None if delta is None or new is None else
                                  bool((delta > 0) != (new > 0) or abs(new - delta) > .10)}
            leave_out[bucket] = changes
        del table["buckets"]["_sensitivity"]
        table["leave_one_bucket_out"] = leave_out
    for section in ("rank", "delta_selection", "inblock_validity"):
        for row in table[section].values():
            row["states_expected"] = len(states)
    table["split_half"]["states_expected"] = len(states)
    for label in A.EVENTS:
        table["selection_intervals"][label].update(states_used=table["delta_selection"][label]["states_used"],
                                                    states_expected=len(states))
    return table


def offset_gate(design, info, results, checked):
    result = G.evaluate(design, info, results, checked, native=False)
    result["G1_prime"] = {**result.pop("G1"), "tested": True}
    result["G2_prime"] = result.pop("G2")
    del result["stage2_trigger"]
    for label, row in result["events"].items():
        reference = results["M"]["rho"][label]
        if (row["grid_states"], row["effective_states"], row["base_rate"], row["delta_rho"], row["delta_rho_within"]) != (
                reference["grid_states"], reference["effective_states"], reference["base_rate"], reference["delta_rho"], reference["delta_rho_within"]):
            raise ValueError(f"gate/results disagree on the analyzable subset of {label}")
        row["states_expected"] = len(A.order_states(design, "M"))
        row["tested"] = row["included"] and label in result["holm_order"]
    return result


def components_stat(design, states, label):
    return {state: A.state_components(A.state_matrix(design, "M", label, state)) for state in states}


def rho_from_components(items, column_count):
    candidate = max(0.0, sum((row["MS_c"] - row["MS_r"]) / column_count for row in items))
    residual = sum(row["MS_r"] for row in items)
    return residual / (candidate + residual) if candidate + residual else None


def compare_native(native, offset):
    states = A.order_states(offset, "M")
    if A.order_states(native, "M") != states or any(native["meta"][state]["source_group"] != offset["meta"][state]["source_group"]
                                                     or native["start"][state] != offset["start"][state] for state in states):
        raise ValueError("native and offset comparison does not have the same state/source/start grid")
    designs = native, offset
    candidates = 4, 7
    rng = np.random.default_rng(A.BOOTSTRAP_SEED)
    samples = [A.stratified_bootstrap_indices(offset, "M", rng, states) for _ in range(A.BOOTSTRAP_N)]
    output = {"candidate_counts": list(candidates), "states_expected": len(states), "bootstrap": {"n": A.BOOTSTRAP_N,
              "seed": A.BOOTSTRAP_SEED, "draws_sha256": A.digest(samples)}, "comparisons": {}}

    def compare(name, data, statistic):
        eligible = [state for state in states if state in data[0] and state in data[1]]
        universe = set(eligible)
        points = [statistic([table[state] for state in eligible]) for table in data]
        diffs = []
        for sample in samples:
            common = [state for state in sample if state in universe]
            left, right = [statistic([table[state] for state in common]) for table in data]
            if left is not None and right is not None:
                diffs.append(right - left)
        output["comparisons"][name] = {"native": points[0], "offset": points[1],
            "delta_offset_minus_native": points[1] - points[0] if all(value is not None for value in points) else None,
            "lo": float(np.percentile(diffs, 2.5)) if diffs else None, "hi": float(np.percentile(diffs, 97.5)) if diffs else None,
            "n_valid": len(diffs), "states_used": len(eligible), "states_expected": len(states), "state_ids": eligible}

    heads = [{state: A.state_headroom(A.state_matrix(design, "M", "success", state)) for state in states} for design in designs]

    def ratio(headroom):
        denominator = sum(row["O1"] for row in headroom)
        return sum(row["OL"] for row in headroom) / denominator if denominator else None

    compare("RL_success", heads, ratio)
    for label in LABELS:
        subset = paired_states(offset, states, label)
        compare(f"rho_{label}", [components_stat(design, subset, label) for design in designs],
                lambda values: rho_from_components(values, offset["columns_N"]))
        compare(f"n_diff_r1_{label}", [{state: int(differs(A.state_matrix(design, "M", label, state))[0])
                                        for state in states} for design in designs], lambda values: sum(values) if values else None)
        rank_values = [{state: A.state_rank_correlation(design, "M", label, state, direction=-1 if label == "E_drop" else 1)
                        for state in states} for design in designs]
        for metric, name in enumerate(("spearman", "kendall")):
            compare(f"rank_{name}_{label}", [{state: values[metric] for state, values in data.items() if values[metric] is not None}
                                             for data in rank_values], lambda values: float(np.mean(values)) if values else None)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chain", required=True, type=Path)
    parser.add_argument("--screen", action="store_true")
    parser.add_argument("--recal", action="store_true")
    parser.add_argument("--with-fs", action="store_true")
    parser.add_argument("--allow-partial", action="store_true")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    chain = args.chain.resolve()
    stage2 = chain / "stage2"
    if args.allow_partial:
        if args.out is None or args.screen or args.with_fs:
            parser.error("exploration requires --out and only supports the M layer")
        temporary_output(chain, args.out)
    elif args.out is not None:
        parser.error("--out is reserved for --allow-partial")
    _, manifest, digest = frozen_inputs(chain, args.recal)
    index = manifest_rows(chain, manifest)
    phases = phase_sets(manifest, index)
    paths = inventory(chain, manifest, index, digest, digest=True)
    if args.screen:
        require_cells(phases["B"] | phases["C"], paths, index, exact=True)
        physical = read_json(stage2 / ("physical_B_recal.json" if args.recal else "physical_B.json"))
        if physical["status"] != "pass" or physical["protocol_sha256"] != digest:
            raise ValueError("screening requires passing physical B checks for this protocol")
        design = build_design(chain, manifest, index, paths, {"M": manifest["layers"]["M"]}, 1)
        result = screen_design(design)
        result.update(protocol_sha256=digest, stage_B_logical=24, stage_C_new=168, offset_cells_r1=180, native_cells_r1=30)
        write_json(stage2 / "screening.json", result)
        print(result["status"], result["n_succ_diff"], result["n_event_diff"], result["S1"], result["S2"])
        return
    layers = ("M", "F", "S") if args.with_fs else ("M",)
    checked = coverage(chain, manifest, index, paths, layers, allow_partial=args.allow_partial)
    checked["protocol_sha256"] = digest
    ordered = {layer: [state for state in manifest["layers"][layer] if checked["per_state"][state]["complete"]] for layer in layers}
    if any(not states for states in ordered.values()):
        raise ValueError("no complete state grids in the requested layers")
    if not args.allow_partial:
        screen = read_json(stage2 / "screening.json")
        if screen["status"] != "screening_pass" or screen["protocol_sha256"] != digest:
            raise ValueError("formal analysis requires an accepted C screen for this protocol")
    design = build_design(chain, manifest, index, paths, ordered, 8)
    info = {key: checked[key] for key in ("final", "partial", "coverage", "layers", "offsets_expected", "offsets_found", "native_reused", "protocol_sha256")}
    info.update(exploratory_extension=True, candidate_count=7, column_count=8, bootstrap={"n": 2000, "seed": 195})
    results = {"info": info, **{layer: layer_tables(design, layer) for layer in layers}}
    if args.allow_partial:
        write_json(args.out, results)
        return
    results["overall"] = {"measured": False, "reason": "加权总体未计算；需要完整 F/S"}
    if args.with_fs:
        R.MANIFEST_PATH[0] = chain / "stage0/candidates.json"
        results["overall"] = {"measured": True, **R.overall_table(design), "buckets": R.overall_buckets(design)}
    gate = offset_gate(design, info, results, checked)
    native = build_design(chain, manifest, index, paths, {"M": ordered["M"]}, 8, native=True)
    comparison = compare_native(native, design)
    write_json(stage2 / "complete_grid.json", checked)
    write_json(stage2 / "results.json", results)
    write_json(stage2 / "gate.json", gate)
    write_json(stage2 / "native_vs_offset.json", comparison)
    print(checked["coverage"], gate["G1_prime"], gate["G2_prime"])


if __name__ == "__main__":
    main()
