"""Freeze the v2 protocol, or its single physical-only κ amendment."""
import argparse
from datetime import datetime
from pathlib import Path

from common import analysis_sources, frozen_inputs, read_json, sha, write_json
from generate_offset_manifest import build_manifest
from validate_stage2_complete import manifest_rows, phase_sets

SCRIPTS = ("common.py", "offsets.py", "generate_offset_manifest.py", "validate_stage2_complete.py",
           "run_analysis_offsets.py", "estimator_checks_k7.py", "build_protocol.py", "gpu_preflight.py",
           "run_offsets.py", "physical_checks.py", "verify_stage1.py", "stage1_regress.py")
FROZEN_DATA = ("stage0/candidates.json", "stage0/events/events_r0.csv", "stage0/events/initial_heights.json",
               "stage1/stage1_context.py", "stage1/repeated_continuation.py", "stage2/action_to_metres.json",
               "stage2/offsets_manifest.json", "stage2/offset_manifest.json", "stage2/gap_pre_gpu.json",
               "stage2/stage1_reference.json", "stage2/stage1_validation.json", "stage2/stage1_regression.json",
               "stage2/estimator_checks.json")
REPO = Path("/home/duankaidi/expierence/WAMFailureRoutes")


def freeze_file(path, payload):
    checksum = path.with_suffix(".sha256")
    if path.exists() or checksum.exists():
        raise FileExistsError(f"refusing to rewrite freeze: {path}, {checksum}")
    write_json(path, payload)
    digest = sha(path)
    with checksum.open("x", encoding="ascii", newline="\n") as stream:
        stream.write(f"{digest}  {path.name}\n")
    return digest


def original(chain, spec):
    stage2 = chain / "stage2"
    validation = read_json(stage2 / "stage1_validation.json")
    regression = read_json(stage2 / "stage1_regression.json")
    checks = read_json(stage2 / "estimator_checks.json")
    grid = validation["grid"]
    if (validation["status"] != "pass" or not grid["final"] or grid["unique_cells"] != 2240
            or grid["coverage"] != "M 30/30, F 8/8, S 32/32" or grid["partial"]
            or any(grid[name] for name in ("missing", "extra", "partial_files", "duplicate_keys", "parse_errors"))):
        raise ValueError("PRECONDITION_BLOCKED: authoritative Stage 1 grid not verified")
    if (not regression["pass"] or regression["candidate_count"] != 4 or regression["runs"] != 2240
            or set(regression["files"]) != {"results.json", "gate.json", "report.md"}
            or not all(row["byte_equal"] and row["reference_unmodified"] for row in regression["files"].values())):
        raise ValueError("Stage 1 bytewise regression has not passed")
    if (not checks["pass"] or not checks["independent_synthetic_outcomes"] or checks["candidate_count"] != 7
            or set(checks["checks"]) != {"flow", "known_answer", "permutation", "pairing_boundary"}
            or not all(item["pass"] for item in checks["checks"].values())):
        raise ValueError("independent K_c=7 checks have not passed")
    for path, expected in validation["hashes"].items():
        if sha(chain / path) != expected:
            raise ValueError(f"PRECONDITION_BLOCKED: frozen Stage 1 evidence changed: {chain / path}")
    for name, expected in regression["scripts_sha256"].items():
        if sha(analysis_sources() / name) != expected:
            raise ValueError(f"analysis source differs from regression: {analysis_sources() / name}")
    runtime = {name: sha(REPO / name) for name in ("controlled_runtime.py", "controlled_common.py", "controlled_model.py", "controlled_contracts.py")}
    baseline_runtime = read_json(chain / "stage1/repair_checkpoint.json")["code_sha256"]
    if (any(runtime[name] != baseline_runtime[name] for name in ("controlled_runtime.py", "controlled_common.py")) or
            sha(chain / "stage1/repeated_continuation.py") != baseline_runtime["repeated_continuation.py"]):
        raise ValueError("the Stage 1 simulation runtime has changed")
    manifest = read_json(stage2 / "offset_manifest.json")
    index = manifest_rows(chain, manifest)
    phases = phase_sets(manifest, index)
    gap = read_json(stage2 / "gap_pre_gpu.json")
    if (len(gap["missing_M_offsets"]) != 1440 or {tuple(row["cell"]) for row in gap["missing_M_offsets"]}
            != phases["B"] | phases["C"] | phases["D"]):
        raise ValueError("Stage A gap inventory differs from phase union")
    if any(path.is_file() for path in (stage2 / "runs").rglob("*")):
        raise ValueError("cannot freeze initial protocol over a nonempty offset tree")
    payload = {"schema_version": 2, "status": "frozen", "frozen_at": datetime.now().astimezone().isoformat(),
               "spec": "prompts/goal_headroom_stage2_offsets_20261126_v2.md", "spec_sha256": sha(spec),
               "scope": "Authorized exploratory Stage 2 only; does not change native G1/G2, no Stage 3/4 and no formal test data.",
               "manifest": "stage2/offset_manifest.json", "m_states": manifest["layers"]["M"],
               "optional_fs_states": {layer: manifest["layers"][layer] for layer in ("F", "S")},
               "check_state_order": 'SHA256(UTF8("stage2-check" + NUL + state_id)), ascending; first two frozen M states',
               "check_states": manifest["check_states"], "K_c": 7, "K": 8, "repetitions": list(range(1, 9)),
               "slots": ["native slot 0, reuse only", "+x", "-x", "+y", "-y", "+z", "-z"],
               "kappa_per_axis": manifest["kappa_per_axis"], "target_cm": 5.0,
               "calibration": ["stage2/action_to_metres.json", "stage2/offsets_manifest.json"],
               "action_rule": "16 unchanged time indices, axes in robot-base coordinates; add κ on action[0:3], then clip [-1,1]; no rotation or gripper change",
               "seed_rule": 'int(digest([20261116, source_group, [decision_step, absolute_step, "rep", r]])[:8], 16); no slot',
               "first_query": "decision_step+16; subsequent queries every 16 executed steps to frozen H=220-decision_step",
               "new_units_by_phase": {phase: len(keys) for phase, keys in phases.items()}, "M_total_offsets": 1440,
               "physical_B": {"pairs": 12, "offset_files": 24, "check_repetitions": [1, 2], "median_window_cm_inclusive": [3.5, 6.5],
                              "displacement": "pooled median of signed robot-axis projection of frame-16 EEF xyz minus native slot0 same state/r",
                              "prefix": "restore frame 0 against native; physical frames 0..16 bitwise equal across r1/r2",
                              "post_block": "at least one pair must have different physical trace after frame 16",
                              "recalibration": "once, only displacement failure with other B checks passing; κ_axis *= 5 cm / axis-specific signed median; requires positive finite medians; preserve original protocol/runs and repeat exactly B; never inspect outcomes to recalibrate"},
               "screen_C": {"r": 1, "logical_offsets": 180, "new_offsets": 168, "native_reused": 30,
                            "S1": "n_succ_diff < 5", "S2": "all four n_event_diff < 10 OR all four base rates outside [0.02,0.98]",
                            "base_rates": "all seven candidates, positive E_hold incidence; offset-only rates also described; diversity compares actual values including E_hold duration",
                            "decision": "stop if either S1 or S2; no significance or G1′/G2′ from screening"},
               "phase_D": "only on C pass; exact tuple set difference; require 1440 unique offset files, zero partial/duplicate/parse errors and 240 native slot0 reuses",
               "phase_E": "optional descriptive F/S only after completed D, G1′ pass and a conservative full-batch GPU/storage projection within caps; never changes M gates",
               "estimands": "stage0/estimands.md; same labels, thresholds and estimators; offset has no r0, no q/p_b",
               "event_thresholds": {"contact_steps": 3, "lift_cm": 3.0, "drop_gap_steps": 5, "drop_cm": 2.0, "drop_closed_command_gt": .5},
               "in_block_predictor": "run the frozen physical event extractor on only frames 0..16 and actions 1..16; static prefix-only predictor, not a changed whole-trajectory label",
               "bootstrap": {"n": 2000, "seed": 195, "resample": "source_group within layer", "holm_zero_p": 1 / 2001},
               "G1_prime": "M OL point >= 0.05 and clustered 95% lower bound > 0",
               "G2_prime": "paired exclusions; grid and effective states >=10; base rate in [.02,.98], L3 positive share >=.02 without upper bound, L4 joint lift and drop; delta >=.10 and Holm lower >0 and within-state delta >0; untested distinct from failure",
               "comparison": "only RL, rho and rank across Kc=4 and Kc=7 on shared state/cluster draws; r1 dispersion counts as description; never compare absolute O across sets",
               "progress": "G2′ passes or Holm rank-difference lower bound >0; must obtain separate authorization for Stage 3",
               "gpu": {"cap_hours": 25, "one_card_serial": True, "physical_mapping_required": True,
                       "sharing": "only with verified process identities and stable documented memory margin; do not disturb other workloads"},
               "storage": {"cap_gib": 256, "free_reserve_gib": 30},
               "historical_gpu_allowance_seconds": 120,
               "historical_gpu_note": "Pre-v2 discarded draft did start a model, no offset queries/trajectories. Model nvidia-smi 15:40:36 and zero-row summary 15:41:11; precise reservation/UUID not verified. 120 seconds charged conservatively, not measured time.",
               "bound_files": {**validation["hashes"], **{path: sha(chain / path) for path in FROZEN_DATA},
                               **{f"stage2/{name}": sha(stage2 / name) for name in SCRIPTS}},
               "analysis_sha256": regression["scripts_sha256"], "runtime_sha256": runtime}
    print("Stage A frozen", freeze_file(stage2 / "protocol.json", payload), flush=True)


def recalibrate(chain):
    stage2 = chain / "stage2"
    protocol, initial, digest = frozen_inputs(chain)
    target = stage2 / "protocol_kappa_recal.json"
    if target.exists() or target.with_suffix(".sha256").exists() or (stage2 / "offset_manifest_kappa_recal.json").exists():
        raise FileExistsError("one κ recalibration already recorded; no overwrite or further retry")
    first = read_json(stage2 / "physical_B.json")
    checkpoint = read_json(stage2 / "checkpoints/B.json")
    if (first["status"] != "displacement_outside_window" or first["outcomes_inspected"] or first["protocol_sha256"] != digest
            or not first["prefix_bitwise_equal"] or first["seed_sensitive_pairs"] <= 0 or checkpoint["status"] != "completed"
            or (stage2 / "screening.json").exists()):
        raise ValueError("κ may only be recalibrated once from the first B physical displacement failure")
    medians = first["signed_displacement_by_axis_median_cm"]
    if not all(0 < medians[axis] < float("inf") for axis in "xyz"):
        raise ValueError(f"cannot invert a nonpositive or nonfinite signed displacement: {medians}")
    kappas = {axis: initial["kappa_per_axis"][axis] * 5 / medians[axis] for axis in "xyz"}
    manifest = build_manifest(chain, kappas=kappas)
    index = manifest_rows(chain, manifest)
    phase_sets(manifest, index)
    name = "stage2/offset_manifest_kappa_recal.json"
    write_json(chain / name, manifest)
    (stage2 / manifest["run_dir"]).mkdir()
    amendment = {**protocol, "frozen_at": datetime.now().astimezone().isoformat(), "manifest": name,
                 "kappa_per_axis": kappas, "prior_protocol_sha256": digest, "recalibration_count": 1,
                 "recalibration_signed_medians_cm": medians,
                 "bound_files": {**protocol["bound_files"], name: sha(chain / name),
                                 "stage2/physical_B.json": sha(stage2 / "physical_B.json"),
                                 "stage2/checkpoints/B.json": sha(stage2 / "checkpoints/B.json"),
                                 "stage2/protocol.json": digest}}
    print("κ amendment frozen", freeze_file(target, amendment), kappas, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chain", type=Path, required=True)
    parser.add_argument("--spec", type=Path)
    parser.add_argument("--recal", action="store_true")
    args = parser.parse_args()
    if args.recal:
        recalibrate(args.chain.resolve())
    elif args.spec is None:
        parser.error("--spec is required for the initial freeze")
    else:
        original(args.chain.resolve(), args.spec)


if __name__ == "__main__":
    main()
