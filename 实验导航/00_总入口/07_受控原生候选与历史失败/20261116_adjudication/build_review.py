"""Build a new local audit revision and a non-executable collection decision."""
import csv
import hashlib
import json
import shutil
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
OLD = REPO / "outputs/controlled_action_consequence_20261115_cpu_audit"
DATA = REPO / "outputs/controlled_action_consequence_20261115"


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(name, value):
    (HERE / name).write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


raw = read(HERE / "raw_verification.json")
assert not raw["issues"], raw["issues"]
assert all(n == raw["counts"]["candidates"] for n in raw["checks"].values())
old_plan = read(REPO / "plans/controlled_action_consequence_20261115.json")
sources = read(DATA / "manifests/sources.json")
budgets = read(DATA / "qa/resource_summary.json")
hash_manifest = read(OLD / "audit_file_hashes.json")
hash_checks = []
for name, expected in hash_manifest["generated_key_outputs_excluding_self"].items():
    f = OLD / name
    hash_checks.append({"set": "old_audit", "file": str(f), "matches": sha(f) == expected["sha256"]})
for expected in hash_manifest["artifacts"]:
    f = DATA / expected["relative"]
    hash_checks.append({"set": "original_delivery", "file": str(f), "matches": sha(f) == expected["expected_sha256"]})

task_stats = defaultdict(lambda: {"groups": set(), "mixed_groups": set(), "mixed_states": 0})
for s in raw["state_results"]:
    task_stats[s["task"]]["groups"].add(s["source_group"])
    if s["mixed"]:
        task_stats[s["task"]]["mixed_groups"].add(s["source_group"])
        task_stats[s["task"]]["mixed_states"] += 1
per_task = old_plan["sources"]["groups_per_task"]["development"]
projected = {}
for task, stat in task_stats.items():
    n = len(stat["groups"])
    projected[task] = {
        "observed_fit_pilot_groups": n, "development_budget_groups": per_task,
        "conditional_expected_mixed_groups": per_task * len(stat["mixed_groups"]) / n,
        "conditional_expected_mixed_states": per_task * stat["mixed_states"] / n,
    }
projection = {
    "development_budget_groups": per_task * len(task_stats),
    "observations": raw["counts"],
    "per_task": projected,
    "conditional_expected_mixed_groups": sum(x["conditional_expected_mixed_groups"] for x in projected.values()),
    "conditional_expected_mixed_states": sum(x["conditional_expected_mixed_states"] for x in projected.values()),
    "formula": "sum over tasks: development groups * observed fit-pilot outcome count / observed fit-pilot groups",
    "scope": "Conditional linear extrapolation of the old sampling protocol; no probability claim, no model for the new protocol.",
    "new_protocol_yield": None,
    "actual_acceptance_probability": None,
    "old_duplicate_rule_aliases": [
        "current_native_fixed_branch_observation", "prefix_already_successful_false_only", "existing_task_proportion",
    ],
}
write("projection_corrected.json", projection)

with (HERE / "counts_by_candidate_slot.csv").open("w", encoding="utf-8", newline="") as stream:
    writer = csv.DictWriter(stream, fieldnames=["candidate_slot", "candidates", "successes", "failures"])
    writer.writeheader()
    for slot in range(4):
        records = [r for r in raw["candidate_results"] if r["candidate_slot"] == slot]
        writer.writerow({"candidate_slot": slot, "candidates": len(records),
                         "successes": sum(r["success"] for r in records),
                         "failures": sum(not r["success"] for r in records)})
write("field_semantics.json", {
    "step_success": {"writer": "controlled_runtime.py branch(): env.check_success() after every env.step()",
                     "hdf5": "truth/success", "status": "present", "recomputed_records": 168},
    "controller_state": {"writer": "controller_state() -> capture() -> branch()",
                         "hdf5": "truth/controller_json", "status": "present and parseable",
                         "scope": "Recorded controller fields, not a standalone proof of complete restorable simulator state.",
                         "all_frame_keys": raw["controller_fields_present_in_every_frame"]},
    "contact_time": {"hdf5": "truth/finger_contacts",
                     "definition": "First stored control-step index with any recorded target/finger contact; index 0 means already touching at the branch start.",
                     "scope": "Observed contact at stored control steps, not exact substep contact onset.",
                     "status": "derivable"},
    "grasp_drop_placement_events": {"status": "require separate operational definitions"},
})

metadata = read(OLD / "metadata_baselines.json")
demo = metadata["baselines"]["demo_only"]["splits"]["task_stratified"]
audit = {
    "date_local": "2026-11-16",
    "verdict": "Old pilot failed its prespecified data qualification gates; no evidence supports current cross-source action-selection benefit.",
    "counts": raw["counts"],
    "checks": raw["checks"],
    "development_observed_candidates": 0,
    "old_pilot_gate": {
        "mixed_pairs": {"observed": 6, "required": old_plan["qualification"]["pilot_mixed_pairs_minimum"]},
        "mixed_groups": {"observed": 1, "required": old_plan["qualification"]["pilot_independent_groups_minimum"]},
    },
    "metadata_candidate_split": {k: demo[k] for k in ("balanced_accuracy", "n", "failures", "any_demo_leakage", "any_group_leakage")},
    "metadata_interpretation": "Candidate classification with overlapping groups; demo-only scores tie the four same-state candidates and do not establish action ranking or transfer.",
    "dino": read(OLD / "audit_summary.json")["dino_audit"],
    "old_duplicate_count_files": {
        "same_sha256": sha(OLD / "independent_counts.json") == sha(OLD / "independent_recount_corrected.json"),
        "interpretation": "Duplicate serialization of one computation; not independent replication.",
    },
    "old_hash_checks": hash_checks,
    "hash_check_summary": {
        label: {"checked": sum(x["set"] == label for x in hash_checks),
                "matched": sum(x["set"] == label and x["matches"] for x in hash_checks)}
        for label in ("old_audit", "original_delivery")
    },
    "old_report_hash_transcription": "The prior conversation's mistyped digest was not supplied; no independent claim about that transcription is made.",
    "revision_scope": "This directory supersedes the old audit's source binding, counts, field semantics, projection and interpretations. Original files and production audit scripts remain unchanged.",
}
write("audit_revision.json", audit)

observed = {p["source_group"] for p in raw["prefix_records"]}
new_pilot = []
for task in sorted(task_stats):
    pool = [r for r in sources["rows"] if r["task"] == task and r["split"] == "fit" and r["source_group"] not in observed]
    pool.sort(key=lambda r: hashlib.sha256(("20261116|dense_native_pilot|" + r["source_group"]).encode()).hexdigest())
    assert len(pool) >= 8
    new_pilot.extend({k: r[k] for k in ("task", "source_group", "source_demo_id", "split")} for r in pool[:8])
assert len({r["source_group"] for r in new_pilot}) == 16
steps = list(range(0, 300 - 16 + 1, 16))
proposal = {
    "schema_version": 1,
    "date_local": "2026-11-16",
    "status": "decision_only_not_execution_authorization",
    "execution_authorized": False,
    "document": "decision.md",
    "parent_protocol": str(REPO / "plans/controlled_action_consequence_20261115.json"),
    "parent_protocol_sha256": sha(REPO / "plans/controlled_action_consequence_20261115.json"),
    "research_goal": old_plan["question"],
    "benchmark_decision": "Keep the existing two tasks and benchmark for one bounded new pilot.",
    "selection_decision": "Cover every eligible 16-control-step policy decision time, without candidate-outcome screening.",
    "tasks": [t["name"] for t in old_plan["tasks"]],
    "source_manifest_sha256": sha(DATA / "manifests/sources.json"),
    "total_initial_association_groups": 80,
    "groups_per_task": old_plan["sources"]["groups_per_task"],
    "independence": "Preserve source-demo and initial-state unions; apply actual-branch-state unions and fail on cross-partition collisions. Do not replace exhausted groups or count time windows as independent sources.",
    "new_pilot": {"groups": 16, "per_task": 8, "partition": "fit", "sources": new_pilot,
                  "old_pilot_sources_excluded": sorted(observed),
                  "selection": "sha256('20261116|dense_native_pilot|' + source_group), first 8 uncollected fit groups per task"},
    "collection": {
        "prefix": "Same frozen default policy from source initial XML/state; same settling and prefix policy seed as parent protocol.",
        "branch_steps": steps,
        "eligibility": "At time t, no success or true termination has occurred through t; t+16 <= 300. Decide using current/past information only.",
        "candidate_set": "Exactly 4 frozen native policy samples per eligible state; retain all four including all-success and all-failure sets.",
        "candidate_seeds": old_plan["collection"]["proposal_seed_rule"],
        "partition_and_proposal_seed": old_plan["sources"]["partition_seed"],
        "action_horizon": 16,
        "episode_step_limit": 300,
        "continuation": old_plan["collection"]["continuation"],
        "continuation_seed_rule": old_plan["collection"]["continuation_seed_rule"],
        "short_term_target": "exact t+16",
        "label": old_plan["collection"]["label"],
        "designed_perturbations": False,
        "future_label_screening": False,
        "maximum_states_per_group": len(steps),
        "maximum_states_new_pilot": 16 * len(steps),
        "maximum_candidates_new_pilot": 16 * len(steps) * 4,
        "maximum_states_development": 20 * len(steps),
        "maximum_candidates_development": 20 * len(steps) * 4,
        "maximum_states_full": 80 * len(steps),
        "maximum_candidates_full": 80 * len(steps) * 4,
        "yield_forecast": None,
        "old_data_reuse": "Only in fit after explicit contract equivalence and hash verification; never in the new pilot. Keep old identities and old pilot failure.",
    },
    "qualification": old_plan["qualification"],
    "qualification_interpretation": "All numeric gates retained as prespecified investment gates. They are not a power calculation or a guarantee of statistical precision.",
    "evaluation": {
        "population": "Unsuccessful states along the frozen policy's prefixes at eligible decision times; closed-loop distribution shift requires later validation.",
        "weighting": old_plan["evaluation"]["weighting"],
        "independent_unit": "source association group within task",
        "separate_endpoints": ["candidate success classification", "same-state four-action ranking", "selected-action terminal success"],
        "oracle_headroom": "Report weighted oracle-success minus default-first-candidate success descriptively. After the direct-action baseline is frozen, compute the oracle upper bound relative to that baseline; only the matching comparator can establish that the parent's 0.03 oracle-over-direct gain gate is unattainable.",
        "future_evidence": "Real-future oracle first; DINO separation alone is descriptive and cannot establish selection benefit.",
    },
    "stopping": [
        "Any source-isolation, identity, restoration, action/input uniqueness or label-integrity failure pauses collection for correction.",
        "Assess the new pilot once after all 16 predeclared groups are complete; fewer than 50 mixed pairs or fewer than 8 mixed source groups stops expansion.",
        "Passing the pilot only allows consideration of full collection under a later execution instruction; it does not imply development acceptance.",
        "Full development requires 20 groups, at least 40 mixed states, at least 16 mixed groups total and at least 8 per task, plus the unchanged engineering gates.",
        "If the complete development dataset fails, stop model-training investment on this protocol; do not lower thresholds or select replacement groups by outcomes.",
        "Resource exhaustion before a complete stage is recorded as incomplete, not as a statistical failure or success; do not reset budgets or borrow other stages' GPU hours.",
        "No automatic additional pilot, benchmark replacement, sampling, training, downloading or formal-test access.",
    ],
    "resources": {
        "data_root_planned": "/srv/wam/data/WAMFailureRoutes/controlled_action_consequence_20261116_dense_native",
        "gpu_hour_caps_cumulative_with_old_run": {"restore_and_pilot": 8, "full_collection": 32},
        "last_saved_budget_snapshot": budgets["budgets"],
        "snapshot_time": budgets["time"],
        "refresh_live_ledger_before_any_authorized_run": True,
        "storage_cap_GiB_old_and_new_combined": 128,
        "free_space_reserve_GiB": 30,
        "uv_required": True,
        "pre_gpu": "Check nvidia-smi, set CUDA_VISIBLE_DEVICES explicitly and avoid occupied devices/processes.",
    },
    "implementation_before_future_execution": [
        "Bind audit source mapping by actual candidate prefix path, file hash and content; preserve frozen historical identity.",
        "Use this protocol's partition budgets, group/state weights and unique selection rules.",
        "Update prefix coverage and the stage launcher for dense decision times; bind new code, protocol and execution identities explicitly.",
        "Freeze exact executed source snapshots, dependency versions, uncommitted patches and hashes; validate all new manifests before simulation.",
    ],
}
write("collection_decision.json", proposal)

snapshot = HERE / "code_snapshot"
snapshot.mkdir(exist_ok=True)
for name in ("controlled_common.py", "controlled_runtime.py", "controlled_cpu_audit.py"):
    shutil.copyfile(REPO / name, snapshot / name)
shutil.copyfile(REPO / "plans/controlled_action_consequence_20261115.json", snapshot / "parent_protocol.json")

manifest = {
    "verification_runtime": "Remote: PYTHONDONTWRITEBYTECODE=1 /srv/wam/user/.local/bin/uv run --offline --no-project python -",
    "verification_transport": "Local verify_raw.py supplied to SSH stdin using PowerShell Get-Content -Raw.",
    "local_revision_runtime": "uv run --offline --no-project python outputs/controlled_action_consequence_20261116_adjudication/build_review.py",
    "source_script_snapshot": "verify_raw.py",
    "code_snapshot_scope": "Current inspected local production sources; hashes match server sources. These are not attested historical execution snapshots.",
    "files": {
        str(f.relative_to(HERE)): {"sha256": sha(f), "bytes": f.stat().st_size}
        for f in sorted(HERE.rglob("*")) if f.is_file() and f.name != "artifact_manifest.json"
    },
    "manifest_self_excluded": True,
}
write("artifact_manifest.json", manifest)
print(json.dumps({
    "old_hashes": audit["hash_check_summary"],
    "development_projection": [projection["conditional_expected_mixed_states"], projection["conditional_expected_mixed_groups"]],
    "new_pilot_groups": len(new_pilot),
    "dense_steps": steps,
    "maximum_development_candidates": proposal["collection"]["maximum_candidates_development"],
    "revision_files": len(manifest["files"]),
}, indent=2))
