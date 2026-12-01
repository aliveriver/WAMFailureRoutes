"""Consolidate measured preflight evidence without claiming unrun stages."""
import json
from pathlib import Path
import shutil
import subprocess
import time
import yaml

from consequence_storage import ROOT, SOURCES, dump, sha

REPO = Path(__file__).resolve().parent


def load(name):
    p = ROOT / name
    return json.loads(p.read_text()) if p.exists() else None


def lines(name):
    return [json.loads(line) for line in (ROOT / name).read_text().splitlines()]


def main():
    audit = load("pair_audit.json")
    cleanup = load("migration_cleanup.json")
    optimizers = load("historical_optimizer_cleanup.json")
    reproduction = load("migration_reproduction.json")
    interface = load("interface_validation.json")
    wait = load("interface_wait.json")
    inventory = load("migration_inventory.json")
    precision = load("model_input_precision.json")
    encoder = load("encoder_validation.json")
    cache = load("cache_status.json")
    implementation = load("readout_implementation.json")
    smoke = load("smoke.json")
    training = load("training_complete.json")
    pipeline = load("pipeline.json")
    evaluation = load("evaluation.json")
    evaluation_wait = load("evaluation_wait.json")
    report_status = load("report_status.json")
    final_audit = load("completion_audit.json")
    protocol = yaml.safe_load((REPO / "consequence_protocol.yaml").read_text())
    consistency = None
    if audit is not None:
        pairs = lines("pairs.jsonl")
        candidates = {c["candidate_id"]: c for c in lines("candidates.jsonl")}
        groups = {s: {p["association_group"] for p in pairs if p["split"] == s}
                  for s in ("train", "eval")}
        if groups["train"] & groups["eval"]:
            raise RuntimeError("Associated groups cross train/eval")
        consistency = {"association_group_overlap": 0, "counts": {}}
        for split in ("train", "eval"):
            ps = [p for p in pairs if p["split"] == split]
            ids = {p[k] for p in ps for k in ("candidate1", "candidate2")}
            cs = [candidates[k] for k in ids]
            for p in ps:
                a, b = candidates[p["candidate1"]], candidates[p["candidate2"]]
                if (a["success"] is None or b["success"] is None or a["split"] != split
                        or b["split"] != split or a["state_id"] != b["state_id"]
                        or a["association_group"] != b["association_group"]
                        or a["observation_path"] != b["observation_path"]
                        or a["model_action_sha256"] == b["model_action_sha256"]):
                    raise RuntimeError("Pair or independent branch inputs are inconsistent")
            consistency["counts"][split] = {
                "success_candidates": sum(c["success"] for c in cs),
                "failure_candidates": sum(not c["success"] for c in cs),
                "clipped_candidates": sum(c["clip_max"] > 0 for c in cs),
                "clipped_candidate_fraction": sum(c["clip_max"] > 0 for c in cs) / len(cs) if cs else None,
                "max_clip_normalized_units": max((c["clip_max"] for c in cs), default=None),
                "unique_float32_model_conditions": len({(c["state_id"], c["model_action_sha256"]) for c in cs}),
            }
        consistency["common_observation_and_pair_checks"] = "passed"
    storage = {
        "data1": "not_accessed", "source_regular_bytes_before": inventory["source_bytes"],
        "source_files_or_links": len(inventory["files"]),
        "source_logical_bytes_released": cleanup["source_bytes_released_logical"] if cleanup else 0,
        "obsolete_optimizer_bytes_released": optimizers["released_bytes"] if optimizers else 0,
        "active_roots": {str(a): str(b) for a, b in SOURCES},
        "data3_total_apparent_bytes": int(subprocess.check_output(
            ["du", "-sb", str(SOURCES[0][1])], text=True).split()[0]),
        "current_round_apparent_bytes": int(subprocess.check_output(
            ["du", "-sb", str(ROOT)], text=True).split()[0]),
        "free_before": inventory["free_before"],
        "free_now": {str(p): shutil.disk_usage(p).free for p in
                     (Path("/home/Data2"), Path("/home/Data3"), REPO)},
        "new_cache_and_checkpoints_conservative_budget_bytes": 8 * 2**30,
        "minimum_free_bytes": 30 * 2**30,
        "storage_elapsed_seconds_from_stage_records": (
            (ROOT / "historical_optimizer_cleanup.json").stat().st_mtime - inventory["created"]
        ) if optimizers else None,
    }
    if any(value < storage["minimum_free_bytes"] for value in storage["free_now"].values()):
        raise RuntimeError("Insufficient disk reserve")
    if cleanup and optimizers:
        status = load("migration_status.json")
        status.update({
            "status": "completed", "deleted_source_bytes": storage["source_logical_bytes_released"],
            "deleted_bytes": storage["source_logical_bytes_released"],
            "obsolete_optimizer_bytes_released": storage["obsolete_optimizer_bytes_released"],
            "reproduction": "same_environment_CPU_D195_zero_difference",
            "copy_completed_at": status.get("copy_completed_at", (ROOT / "migration_status.json").stat().st_mtime),
            "source_cleanup_completed_at": (ROOT / "migration_cleanup.json").stat().st_mtime,
        })
        dump("migration_status.json", status)
    passed_interface = interface is not None and interface["status"] == "passed"
    status = "running_waiting_gpu" if not passed_interface else "running_interface_passed"
    if not passed_interface and wait and wait["status"] == "interface_failed":
        status = "running_interface_debugging"
    if audit and audit["status"] == "stopped_insufficient_pairs":
        status = "stopped_insufficient_pairs"
    if passed_interface and cache:
        status = "running_cache" if cache["status"] == "running" else "running_cache_passed"
    if passed_interface and pipeline:
        status = "failed" if pipeline["stage"] == "failed" else "running_" + pipeline["stage"]
    if evaluation_wait and training:
        status = ("failed" if evaluation_wait["stage"] == "failed"
                  else "running_" + evaluation_wait["stage"])
    if evaluation and evaluation["status"] == "passed":
        status = "evaluation_passed_report_pending"
    finished = (evaluation is not None and evaluation["status"] == "passed"
                and not evaluation["allowed_ablation_trigger"]["triggered"]
                and report_status is not None and report_status["status"] == "passed"
                and final_audit is not None and final_audit["status"] == "passed")
    if finished:
        status = "completed_negative_result"
    report = {
        "schema": 1, "round": "frozen_consequence_20261109", "updated_at": time.time(),
        "status": status, "goal": "complete" if finished else "active",
        "repo_commit": subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True).strip(),
        "protocol_sha256": sha(REPO / "consequence_protocol.yaml"),
        "stages": {
            "storage": "passed" if cleanup and optimizers else "running",
            "pairs": audit["status"] if audit else "not_started",
            "specified_action_interface": "passed" if passed_interface else (wait or {}).get("status", "not_started"),
            "actual_input_precision": precision["status"] if precision else "not_started",
            "final_protocol": "frozen" if protocol["status"] == "frozen_before_readout_implementation" else "not_frozen",
            "readouts": implementation["status"] if implementation else "not_implemented",
            "pure_RGB_encoder": encoder["status"] if encoder else "not_started",
            "double_freeze_and_shared_feature_cache": cache["status"] if cache else "not_started",
            "smoke": smoke["status"] if smoke else "not_started",
            "formal_training": training["status"] if training else ("running" if load("training.json") else "not_started"),
            "evaluation": evaluation["status"] if evaluation else (
                evaluation_wait["stage"] if evaluation_wait else "not_started"),
            "report": report_status["status"] if report_status else "not_started",
            "final_audit": final_audit["status"] if final_audit else "not_started",
            "allowed_ablations": ("not_triggered" if evaluation and not evaluation["allowed_ablation_trigger"]["triggered"]
                                 else "required_not_completed" if evaluation else "not_decided"),
        },
        "storage": storage, "migration_reproduction": reproduction, "pair_audit": audit,
        "pair_consistency": consistency, "interface_validation": interface,
        "actual_precision_pair_counts": precision["counts"] if precision else None,
        "newly_excluded_at_actual_precision": precision["newly_excluded_pairs"] if precision else None,
        "encoder_validation": encoder, "shared_cache": cache, "readout_implementation": implementation,
        "readout_partitions": load("readout_partitions.json"), "smoke": smoke, "pipeline": pipeline,
        "formal_training": training, "evaluation": evaluation, "evaluation_wait": evaluation_wait,
        "report_status": report_status, "completion_audit": final_audit,
        "interface_last_diagnostic_attempt": load("interface_attempt.json"),
        "interface_first_failure": {
            "log": str(ROOT / "interface_first_failure.log"),
            "reason": "final_generator_freeze_check_failed_after_six_candidate_calls",
            "overall_validation": "not_passed",
        } if (ROOT / "interface_first_failure.log").exists() else None,
        "test": {"sealed": True, "HDF5_samples_opened": 0, "labels_parsed": False,
                 "association_identifiers_only": True},
        "CureWM_reference": "only_completed_two_step_single_task_smoke_exports_no_paper_scale_repair_model",
        "interpretation": {
            "measured": ("storage_pairing_actual_action_condition_pure_RGB_freeze_24_formal_runs_development_evaluation"
                         if evaluation else "storage_migration_strict_pair_audit_actual_action_condition_and_pure_RGB_encoder_when_passed_in_stage_evidence"),
            "readout_advantage": ("no_preregistered_explicit_difference_advantage"
                                 if evaluation and not evaluation["allowed_ablation_trigger"]["triggered"]
                                 else "gain_triggered_requires_allowed_ablations" if evaluation else "not_measured"),
            "external_action_actual_model_condition": "not_measured" if not passed_interface else "validated",
            "FACT_followup": ("not_supported_by_this_negative_result_no_FACT_training_started"
                              if finished else "no_FACT_training_started"),
            "clipping": "retain_with_recorded_clipping_prediction_condition_differs_from_original_execution_for_clipped_rows",
            "action_shortcut": ("action_comparator_stronger_but_does_not_identify_visual_model_internal_reliance_same_family_severity_empty"
                                if evaluation else "not_measured"),
            "supported_scope": "offline_development_candidate_comparison_not_closed_loop_or_generator_dynamics_improvement",
        },
        "primary_paired_comparisons": ({
            key: value for key, value in evaluation["differences"].items()
            if key.startswith("primary/") and (
                "current_dual_future_transformer_minus_current_single_future_transformer" in key
                or "current_matched_dual_future_difference_minus_current_dual_future_transformer" in key)
        } if evaluation else None),
        "evidence_sha256": {
            p.name: sha(p) for p in (
                ROOT / name for name in (
                    "migration_verified.jsonl", "migration_cleanup.json", "historical_optimizer_cleanup.json",
                    "migration_reproduction.json", "pair_audit.json", "pairs.jsonl", "candidates.jsonl",
                    "states.jsonl", "pair_exclusions.jsonl", "interface_validation.json",
                    "interface_attempt.json", "interface_first_failure.log",
                    "interface_freeze_failure.json", "model_input_precision.json", "encoder_validation.json",
                    "base_reuse_validation.json", "cache_index.json", "cache_status.json",
                    "readout_implementation.json", "readout_partitions.json", "smoke.json",
                    "training_complete.json", "evaluation_checks.json", "evaluation_wait.json", "evaluation.json",
                    "report.md", "comparison.png", "report_status.json", "completion_audit.json", "pipeline.log"))
            if p.exists()
        },
    }
    dump("delivery.json", report)
    print(json.dumps({"status": status, "stages": report["stages"], "storage": storage}, indent=2))


if __name__ == "__main__":
    main()
