"""Reconcile Stage 2 tuple, gate, resource and document evidence; fail on mismatch."""
from __future__ import annotations

import argparse
from math import fsum, isclose, sqrt
from pathlib import Path
import re
from statistics import median

from checkpoint_utils import stage_e_checkpoint
from common import cell, check_order, read_json, seed_for, sha, state_prefix, write_json
from finalize_stage2 import LABELS, event_rows, fmt, gate_summary, native_rows, screening_line, weighted_line


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_manifest(chain, protocol, manifest):
    layers = state_prefix(chain)
    require(layers == manifest["layers"] == {"M": protocol["m_states"], **protocol["optional_fs_states"]},
            "manifest layers disagree with frozen state prefixes")
    expected = {(state, slot, rep): layer for layer, states in layers.items() for state in states
                for slot in range(7) for rep in range(1, 9)}
    index = {}
    files = set()
    for row in manifest["entries"] + manifest["extension_entries"]:
        key, path = cell(row), row["expected_path"]
        require(key not in index and path not in files and row["layer"] == expected.get(key),
                f"duplicate or unexpected frozen tuple {key}: {path}")
        require(row["seed"] == seed_for(row["source_group"], row["decision_step"], row["decision_step"] + 16, key[2]),
                f"frozen seed mismatch {key}: {path}")
        index[key] = row
        files.add(path)
    require(index.keys() == expected.keys(), f"frozen tuple mismatch: {sorted(index.keys() ^ expected.keys())}")
    check_states = sorted(layers["M"], key=check_order)[:2]
    require(manifest["check_states"] == protocol["check_states"] == [
        {"state_id": state, "sha256": check_order(state)} for state in check_states], "B check states")
    all_m = {key for key, layer in expected.items() if layer == "M" and key[1] > 0}
    b_set = {key for key in all_m if key[0] in check_states and key[2] in (1, 2)}
    c_set = {key for key in all_m if key[2] == 1} - b_set
    phases = {"B": b_set, "C": c_set, "D": all_m - (b_set | c_set),
              "E": {key for key, layer in expected.items() if layer != "M" and key[1] > 0}}
    require({name: len(keys) for name, keys in phases.items()} == protocol["new_units_by_phase"] ==
            {"B": 24, "C": 168, "D": 1248, "E": 1920}, "phase set cardinalities")
    return layers, index, phases


def verify_checkpoints(stage2, index, phases, digest, weighted, ledger, *, sidecars):
    rows = {name: read_json(stage2 / f"checkpoints/{name}.json") for name in ("B", "C", "D")}
    if (stage2 / "checkpoints/E.json").is_file():
        rows["E"] = stage_e_checkpoint(stage2)
    seen = set()
    for name, row in rows.items():
        where = stage2 / f"checkpoints/{name}.json"
        expected = phases[name]
        complete = name != "E" or weighted
        records = {}
        for record in row["cells"]:
            key = tuple(record["cell"])
            require(key in expected and key not in records and key not in seen,
                    f"duplicate or unexpected {key}: {where} -> {record['file']}")
            spec = index[key]
            require(record["file"] == spec["expected_path"] and record["seed"] == spec["seed"]
                    and record["restore_frame0_equal"] is True and record["bytes"] > 0
                    and re.fullmatch(r"[a-f0-9]{64}", record["sha256"]) is not None,
                    f"invalid checkpoint evidence {key}: {where} -> {record['file']}")
            if sidecars:
                path = stage2.parent / record["file"]
                side = read_json(path.with_suffix(".json"))
                require((side["state_id"], side["offset_slot"], side["repetition"]) == key
                        and (side["data_file"], side["bytes"], side["data_sha256"], side["seed"], side["stage2_protocol_sha256"]) ==
                        (str(path), record["bytes"], record["sha256"], record["seed"], digest)
                        and path.stat().st_size == record["bytes"], f"checkpoint/trajectory sidecar mismatch {key}: {path}")
            records[key] = record
        require(row["protocol_sha256"] == digest and row["count_before"] == len(seen)
                and row["new_expected"] == len(expected), f"phase prerequisites: {where}")
        if complete:
            missing = [(key, index[key]["expected_path"]) for key in sorted(expected - records.keys())]
            require(not missing and row["status"] == "completed" and row["new_verified"] == len(records)
                    and row["count_after"] == len(seen) + len(records), f"incomplete {where}: {missing}")
        else:
            require(row["status"] == "blocked" and len(records) < len(expected), f"unexpected E status: {where}")
        lrow = ledger["phases"][name]
        require((lrow["status"], lrow["new_expected"], lrow["new_verified"], lrow["gpu_seconds"], lrow["hdf5_bytes"]) ==
                (row["status"], len(expected), len(records), row["gpu_budget_seconds"], sum(x["bytes"] for x in records.values())),
                f"resource rollup disagrees with {where}")
        seen.update(records)

    if "E" not in rows:
        require(not weighted and ledger["phases"]["E"]["status"] == "not_run", "E absent but reported as run")
    history = [stage2 / "checkpoints/B_mapping_failed.json", *sorted(
        (stage2 / "history_environment_blocked_20261126/checkpoints").glob("C_attempt*.json"))]
    history_seconds = [read_json(path)["gpu_budget_seconds"] for path in history]
    require(history_seconds == [row["gpu_seconds"] for row in ledger["historical_failed_attempts"]], "historical GPU time mismatch")
    for name, row in rows.items():
        recorded = [item for item in ledger["device_attempts"] if item["phase"] == name]
        require(isclose(fsum(item["gpu_seconds"] for item in recorded), row["gpu_budget_seconds"],
                        rel_tol=0, abs_tol=1e-6)
                and sum(item["committed_cells"] for item in recorded) == len(row["cells"]), f"{name} attempt rollup")
        for item in recorded:
            mapping = item["device_mapping"]
            if mapping:
                require(mapping["cuda"]["uuid"] == mapping["mujoco_egl"]["uuid"] == mapping["uuid"] == item["uuid_observed"]
                        and mapping["cuda"]["pci"] == mapping["mujoco_egl"]["pci"]
                        and mapping["initial_margin_mib"] >= mapping["required_spare_mib"],
                        f"device mapping or margin differs: {item['checkpoint']} {item['name']}")
    return rows, history_seconds


def verify_physical(physical, expected):
    cells = [tuple(row["cell"]) for row in physical["cells"]]
    pairs = [(row["state_id"], row["offset_slot"]) for row in physical["pairs"]]
    sensitive = sum(bool(row["post_16_physical_fields_differ"]) for row in physical["pairs"])
    values = [row["signed_cm"] for row in physical["cells"]]
    require(all(isclose(row["predicted_cm"], 5.0, rel_tol=0, abs_tol=1e-10)
                for row in physical["cells"]), "frozen predicted displacements differ from 5 cm")
    low, high = physical["signed_displacement_window_cm"]
    require(set(cells) == expected and len(cells) == len(expected) == 24 and physical["offset_units"] == 24,
            "physical B cells do not match its frozen set")
    require(physical["status"] == "pass" and physical["event_reader_loadable"] and not physical["outcomes_inspected"]
            and physical["displacement_ok"] and (low, high) == (3.5, 6.5)
            and low <= median(values) == physical["signed_displacement_median_cm"] <= high,
            "physical B signed median or gate mismatch")
    require(set(pairs) == {key[:2] for key in expected} and len(pairs) == physical["pairs_expected"] == 12
            and physical["prefix_bitwise_equal"] and all(not row["prefix_differences"] for row in physical["pairs"])
            and sensitive == physical["seed_sensitive_pairs"] > 0, "physical B prefix or seed-sensitivity mismatch")
    for axis, value in physical["signed_displacement_by_axis_median_cm"].items():
        require(value == median(row["signed_cm"] for row in physical["cells"] if row["axis"][0] == axis),
                f"physical B median mismatch: axis {axis}")


def verify_screen(screen, m_states, native):
    require(screen["offset_cells_r1"] == 180 and screen["native_cells_r1"] == 30 and screen["stage_C_new"] == 168,
            "screening coverage")
    require(set(screen["labels"]) == set(LABELS), "unexpected screening labels")
    for label, row in screen["labels"].items():
        require(row["states_used"] == row["states_expected"] == len(m_states) == 30
                and row["cells"] == 210 and row["offset_only_cells"] == 180
                and isclose(row["positive"] / 210, row["base_rate"], abs_tol=1e-12)
                and isclose(row["offset_only_positive"] / 180, row["offset_only_base_rate"], abs_tol=1e-12)
                and len(set(row["different_state_ids"])) == len(row["different_state_ids"]) == row["n_diff"]
                and set(row["different_state_ids"]) <= set(m_states)
                and native["comparisons"][f"n_diff_r1_{label}"]["offset"] == row["n_diff"], f"screening {label} mismatch")
    differences = {label: screen["labels"][label]["n_diff"] for label in LABELS}
    all_low = all(differences[k] < 10 for k in LABELS[1:])
    all_outside = all(not .02 <= screen["labels"][k]["base_rate"] <= .98 for k in LABELS[1:])
    require(screen["n_succ_diff"] == differences.pop("success") and screen["n_event_diff"] == differences
            and screen["S1"] == (screen["n_succ_diff"] < 5) is False
            and screen["S2_all_counts_below_10"] == all_low and screen["S2_all_rates_outside"] == all_outside
            and screen["S2"] == (all_low or all_outside) is False and screen["status"] == "screening_pass", "screening decision")


def verify_gate(m, gate, manifest, native):
    require(gate["G1_prime"]["point"] == m["headroom"]["OL"] and gate["G1_prime"]["tested"] is True,
            "G1′ and M headroom disagree")
    g1 = gate["G1_prime"]
    require(g1["pass"] == (g1["point"] >= .05 and g1["lo"] > 0), "G1′ decision did not follow its threshold")
    require(set(gate["events"]) == set(LABELS[1:]) and set(m["rho"]) == set(LABELS), "gate event universe")
    ordered = gate["holm_order"]
    require(ordered == [row["label"] for row in gate["holm_stepdown"]], "Holm order")
    passed, blocked = [], False
    for label in LABELS:
        row = m["rho"][label]
        flag = {"E_contact": "start_contact", "E_lift": "start_lifted"}.get(label)
        states = [state for state in manifest["layers"]["M"] if flag is None or not manifest["r0_start_flags"][state][flag]]
        require(row["state_ids"] == states and row["states_used"] == row["grid_states"] == len(states)
                and row["states_expected"] == 30 and 0 <= row["effective_states"] <= len(states), f"paired grid {label}")
        compared = native["comparisons"][f"rho_{label}"]
        require(compared["state_ids"] == states and (row["rho"] is compared["offset"] or
                isclose(row["rho"], compared["offset"], rel_tol=0, abs_tol=1e-12)), f"paired rho {label}")
        if label == "success":
            continue
        event = gate["events"][label]
        for field in ("state_ids", "grid_states", "states_expected", "effective_states", "base_rate", "rho", "delta_rho", "delta_rho_within", "within_states"):
            require(row[field] == event[field], f"gate/results {label}.{field}")
        count_ok = min(row["grid_states"], row["effective_states"]) >= 10
        base = row["base_rate_joint_lift"] if label == "E_drop" else row["base_rate"]
        base_ok = base is not None and (base >= .02 if label == "E_hold" else .02 <= base <= .98)
        require(event["precondition_count_ok"] == count_ok and event["precondition_base_ok"] == base_ok
                and event["included"] == event["tested"] == (label in ordered) == (count_ok and base_ok), f"Holm inclusion {label}")
    for step, label in enumerate(ordered):
        row = gate["events"][label]
        interval = row["holm"]
        alpha = .05 / (len(ordered) - step)
        own = (row["delta_rho"] is not None and row["delta_rho"] >= .10
               and interval["lo"] is not None and interval["lo"] > 0
               and row["delta_rho_within"] is not None and row["delta_rho_within"] > 0)
        expected = "not_tested_blocked_earlier" if blocked else "pass" if own else "fail"
        require(interval["alpha"] == alpha and row["holm_stepdown"] == expected
                and gate["holm_stepdown"][step] == {"label": label, "own_interval_would_pass": own,
                                                     "status": expected, "alpha": alpha}, f"Holm stepdown {label}")
        if expected == "pass":
            passed.append(label)
        blocked = blocked or expected == "fail"
    g2 = gate["G2_prime"]
    require(g2["tested"] == bool(ordered) and g2["passed_events"] == passed
            and g2["pass"] is (bool(passed) if ordered else None), "G2′ tested/pass distinctions")
    require(isclose(m["headroom"]["RL"], native["comparisons"]["RL_success"]["offset"], abs_tol=1e-12), "R^L paired point")
    perm = m["permutation_null"]
    mean, sd, reps = perm["sigma2_c_mean"], perm["sigma2_c_sd"], perm["repeats"]
    require(reps == 2000 and isclose(perm["z_vs_zero"], mean / (sd / sqrt(reps)), abs_tol=1e-12)
            and isclose(perm["z_observed_vs_null"], (perm["observed_sigma2_c"] - mean) / sd, abs_tol=1e-12), "permutation z formulas")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chain", type=Path, required=True)
    parser.add_argument("--verify-sidecars", action="store_true", help="Cross-check every server trajectory sidecar in the checkpoints")
    parser.add_argument("--out", type=Path, help="Recheck without replacing the shared server certificate")
    args = parser.parse_args()
    chain = args.chain.resolve()
    stage2 = chain / "stage2"
    documents = ("protocol", "offset_manifest", "screening", "physical_B", "complete_grid", "results", "gate",
                 "native_vs_offset", "stage1_validation", "stage1_regression", "estimator_checks", "RESOURCE_LEDGER")
    protocol, manifest, screen, physical, grid, results, gate, native, stage1, regression, estimator, ledger = (
        read_json(stage2 / f"{name}.json") for name in documents)
    digest = sha(stage2 / "protocol.json")
    require(protocol["status"] == "frozen" and (stage2 / "protocol.sha256").read_text().split() == [digest, "protocol.json"], "protocol freeze hash")
    for path, expected in protocol["bound_files"].items():
        require(sha(chain / path) == expected, f"frozen file hash mismatch: {chain / path}")
    for name, expected in protocol["analysis_sha256"].items():
        require(sha(stage2 / "analysis_sources" / name) == expected, f"frozen analysis hash mismatch: {name}")
    manifest_sha = sha(stage2 / "offset_manifest.json")
    require(manifest_sha == protocol["bound_files"]["stage2/offset_manifest.json"], "manifest hash mismatch")
    require(all(doc["protocol_sha256"] == digest for doc in (grid, screen, physical, results["info"], gate["design"], ledger)),
            "protocol hash propagation")
    require(stage1["status"] == "pass" and stage1["delivery_bytes_match"] is True
            and stage1["repair_files_hash_verified"] == 600 and stage1["grid"]["unique_cells"] == 2240
            and stage1["grid"]["coverage"] == "M 30/30, F 8/8, S 32/32" and stage1["grid"]["final"]
            and all(not stage1["grid"][name] for name in ("missing", "extra", "partial_files", "duplicate_keys", "parse_errors")), "Stage 1 precondition")
    require(regression["pass"] and regression["candidate_count"] == 4
            and set(regression["files"]) == {"results.json", "gate.json", "report.md"}
            and all(row["byte_equal"] and row["reference_unmodified"] and row["reference_sha256"] == row["recomputed_sha256"] == sha(chain / "stage1" / name)
                    for name, row in regression["files"].items()), "Stage 1 byte regression")
    require(estimator["pass"] and estimator["candidate_count"] == 7 and estimator["independent_synthetic_outcomes"]
            and set(estimator["checks"]) == {"flow", "known_answer", "permutation", "pairing_boundary"}
            and all(row["pass"] for row in estimator["checks"].values()), "independent K_c=7 checks")

    weighted = results["overall"]["measured"]
    layers, index, phases = verify_manifest(chain, protocol, manifest)
    rows, history_seconds = verify_checkpoints(stage2, index, phases, digest, weighted, ledger, sidecars=args.verify_sidecars)
    verify_physical(physical, phases["B"])
    verify_screen(screen, layers["M"], native)
    verify_gate(results["M"], gate, manifest, native)
    final_layers = layers if weighted else {"M": layers["M"]}
    states = set().union(*map(set, final_layers.values()))
    expected_layers = {name: {"grid_states": len(items), "states_expected": len(items)} for name, items in final_layers.items()}
    expected_coverage = ", ".join(f"{name} {len(items)}/{len(items)}" for name, items in final_layers.items())
    require(grid["final"] is True and gate["final"] is True and grid["partial"] is gate["partial"] is False
            and grid["layers"] == expected_layers and grid["coverage"] == gate["coverage"] == expected_coverage
            and set(grid["per_state"]) == states and all(row["complete"] and not row["missing"] for row in grid["per_state"].values())
            and grid["offsets_found"] == grid["offsets_expected"] == len(states) * 6 * 8
            and grid["native_reused"] == len(states) * 8 and grid["partial_files"] == grid["duplicate_keys"] == grid["parse_errors"] == 0
            and all(results["info"][key] == grid[key] for key in results["info"].keys() & grid.keys()), "formal full grid")
    require(grid == read_json(stage2 / "complete_grid_verified.json"), "independent HDF5 validator and analysis disagree")
    require(results["info"]["bootstrap"] == {"n": 2000, "seed": 195} and native["bootstrap"]["n"] == 2000
            and native["bootstrap"]["seed"] == 195 and protocol["bootstrap"]["holm_zero_p"] == 1/2001
            and re.fullmatch(r"[a-f0-9]{64}", native["bootstrap"]["draws_sha256"]) is not None, "bootstrap design")
    if weighted:
        require(results["overall"]["states"] == len(states) == 70 and results["overall"]["headroom"]["states_used"] == len(states), "F/S weighted coverage")
        baseline = stage2 / "baseline_M"
        before = read_json(baseline / "gate.json")
        gate_fields = set(gate) - {"design", "coverage"}
        require(read_json(baseline / "results.json")["M"] == results["M"] and all(gate[key] == before[key] for key in gate_fields)
                and sha(baseline / "native_vs_offset.json") == sha(stage2 / "native_vs_offset.json"), "F/S changed the M-layer analysis")

    total = fsum([*(row["gpu_budget_seconds"] for row in rows.values()), *history_seconds, protocol["historical_gpu_allowance_seconds"]])
    require(ledger["cap_pass"] and ledger["weighted_overall_measured"] is weighted
            and ledger["total_accounted_seconds"] == total and ledger["total_accounted_hours"] == total / 3600
            and total <= protocol["gpu"]["cap_hours"] * 3600, "GPU cap or attempt sum")
    report, delivery, comparison, paired, resource = ((stage2 / name).read_text(encoding="utf-8") for name in
        ("report.md", "交付_第2段结论.md", "repair_comparison.md", "native_vs_offset.md", "RESOURCE_LEDGER.md"))
    for document, text in (("report", report), ("delivery", delivery), ("repair comparison", comparison)):
        for fragment in (expected_coverage, f"`{grid['offsets_found']}/{grid['offsets_expected']}`", gate_summary(gate),
                         screening_line(screen), weighted_line(results, ledger)):
            require(fragment in text, f"{document} missing or changed: {fragment}")
    for line in event_rows(results["M"], gate)[2:]:
        require(line in report.splitlines() and line in delivery.splitlines(), f"documented gate metric: {line}")
    for line in native_rows(native)[2:]:
        require(line in paired.splitlines(), f"documented paired metric: {line}")
    require("rank_spearman_E_contact" in paired and "| 不可估计 | 不可估计 | 不可估计 | — | 0/30 |" in paired,
            "empty paired rank subsets must be reported as not estimable")
    for label, row in screen["labels"].items():
        line = f"| {label} | {fmt(row['base_rate'])} | {row['positive']}/{row['cells']} | {row['n_diff']}/{row['states_expected']} |"
        require(line in report.splitlines(), f"documented screening rate: {line}")
    for name, row in ledger["phases"].items():
        line = f"| {name} | {row['new_verified']}/{row['new_expected']} | {row['gpu_seconds']:.2f} | {row['hdf5_bytes']} | {row['status']} |"
        require(line in resource.splitlines(), f"documented stage resource rollup: {line}")
    shared = [row for row in ledger["device_attempts"] if row["shared"] is True]
    shared_gpu = ledger["shared_gpu"]
    require(shared_gpu["attempts"] == len(shared)
            and shared_gpu["committed_cells"] == sum(row["committed_cells"] for row in shared)
            and isclose(shared_gpu["gpu_seconds"], fsum(row["gpu_seconds"] for row in shared), rel_tol=0, abs_tol=1e-9)
            and shared_gpu["uuids"] == sorted({row["uuid_observed"] for row in shared}),
            "shared GPU attempt accounting")
    shared_line = (f"- GPU 共用汇总：{shared_gpu['attempts']} 次尝试、{shared_gpu['committed_cells']} 个单元、"
                   f"{shared_gpu['gpu_seconds'] / 3600:.4f} GPU 小时；UUID：{', '.join(shared_gpu['uuids']) or '无'}。")
    require(shared_line in resource.splitlines() and f"共用 GPU `{shared_gpu['attempts']}` 次" in delivery,
            "shared GPU accounting must be documented")
    hour_text = f"`{total / 3600:.4f}/{protocol['gpu']['cap_hours']}` GPU 小时"
    require(hour_text in resource and hour_text in delivery and digest in report and manifest_sha in report,
            "documented hours or hashes disagree")
    progress_text = ("预注册进展判据满足（G2′通过）；可考虑另行授权在偏移候选上开展 Stage 3。"
                     if gate["G2_prime"]["pass"] else
                     "预注册的 G2′及事件减成功排序进展判据均未满足。")
    require(f"下一步授权。** Stage 2 不属于原 Goal 自动门控链。{progress_text}" in delivery
            and "任何后续阶段须用户另行授权" in delivery,
            "Stage 3 recommendation and separate-authorization boundary")
    require(f"`{fmt(physical['signed_displacement_median_cm'])}` cm" in report and
            f"`{fmt(physical['signed_displacement_median_cm'])}` cm" in delivery, "documented B displacement")

    outfile = args.out or stage2 / "numbers_check.json"
    write_json(outfile, {"final": True, "pass": True,
        "protocol_sha256": digest, "manifest_sha256": manifest_sha, "manifest_unique_keys": len(index),
        "phase_expected": {name: len(keys) for name, keys in phases.items()},
        "phase_verified": {name: len(row["cells"]) for name, row in rows.items()},
        "coverage": expected_coverage, "offsets_found": grid["offsets_found"], "native_reused": grid["native_reused"],
        "screening": {name: screen[name] for name in ("n_succ_diff", "n_event_diff", "S1", "S2")},
        "G1_prime": gate["G1_prime"], "G2_prime": gate["G2_prime"], "weighted_measured": weighted,
        "server_sidecars_checked": sum(len(row["cells"]) for row in rows.values()) if args.verify_sidecars else None,
        "M_unchanged_by_FS": True if weighted else None,
        "total_accounted_gpu_seconds": total, "checks": ["hashes", "stage1", "independent_K7", "full_tuples", "HDF5_grid_report",
            "B_physical", "C_stop_rules", "M_gate_and_pairing", "permutation_z", "GPU_time_and_device", "reports"]})


if __name__ == "__main__":
    main()
