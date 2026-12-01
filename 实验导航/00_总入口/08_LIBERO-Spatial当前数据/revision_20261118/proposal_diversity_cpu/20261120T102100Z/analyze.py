"""CPU-only, field-selective diagnosis of the frozen 80-source LIBERO sample.

Run with the existing environment through uv run --offline --no-project.
No collector, simulator, model, torch, or formal-test input is imported.
"""
import argparse
import csv
import hashlib
import itertools
import json
import os
import resource
import shutil
import subprocess
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
for variable in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ[variable] = "1"
import h5py
import numpy as np

PROJECT = Path("/srv/wam/data/WAMFailureRoutes")
ROOT = PROJECT / "libero_spatial_action_consequence_20261116"
REV = ROOT / "revision_20261118"
R6 = REV / "directory_first_cpu_20261120_r6"
REPO = Path("/srv/wam/code/WAMFailureRoutes")
SIM = Path("/srv/wam/user/LIBERO-plus/.venv/lib/python3.10/site-packages/robosuite")
PAIRS = list(itertools.combinations(range(4), 2))
GROUPS = {"translation": slice(0, 3), "rotation": slice(3, 6), "gripper": slice(6, 7)}
QUANTILES = [0, .25, .5, .75, .9, .95, .99, 1]


def load(path):
    return json.loads(path.read_text())


def evidence(path):
    return {"path": str(path), "bytes": path.stat().st_size,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def quantiles(values):
    values = [v for v in values if v is not None]
    return dict(zip(map(str, QUANTILES), map(float, np.quantile(values, QUANTILES)))) if values else {}


def classify(proportion):
    if proportion > .9:
        return "COLLAPSED"
    if proportion < .8:
        return "NOT_COLLAPSED"
    return "AMBIGUOUS"


def storage():
    result = subprocess.check_output(["du", "-sb", str(PROJECT)], text=True)
    allocated = subprocess.check_output(["du", "-sx", "--block-size=1", str(PROJECT)], text=True)
    return {"project_apparent_bytes": int(result.split()[0]),
            "project_allocated_bytes": int(allocated.split()[0]),
            "filesystem_free_bytes": shutil.disk_usage(PROJECT).free,
            "project_limit_bytes": 256 * 2**30, "free_reserve_bytes": 30 * 2**30,
            "run_output_limit_bytes": 2 * 2**30}


def distances(actions):
    # All seven execution-input ranges are [-1, 1], including the gripper.
    differences = np.stack([(actions[i] - actions[j]) / 2 for i, j in PAIRS])
    rms = np.stack([np.sqrt(np.mean(differences[:, :, dims] ** 2, axis=(1, 2)))
                    for dims in GROUPS.values()], axis=1)
    maximum = np.stack([np.max(np.abs(differences[:, :, dims]), axis=(1, 2))
                        for dims in GROUPS.values()], axis=1)
    return rms, maximum, differences


def weighted_mean(rows, field, weight):
    if weight == "state":
        return float(np.mean([r[field] for r in rows]))
    groups = defaultdict(list)
    for row in rows:
        groups[row[weight]].append(row[field])
    return float(np.mean([np.mean(values) for values in groups.values()]))


def nine_grid(rows):
    result = []
    for threshold in [.04, .05, .06]:
        temp = [{**r, "near": float(r["D_s"] < threshold)} for r in rows]
        for weight in ["state", "source_group", "task"]:
            p = weighted_mean(temp, "near", weight)
            result.append({"threshold": threshold, "weight": weight,
                           "proportion": p, "classification": classify(p)})
    return result


def aggregate(rows, declared):
    pair_values = [p for r in rows for p in r["pairs"]]
    grid = nine_grid(rows)
    near = sum(r["D_s"] < .05 for r in rows)
    label_groups = {name: [r for r in rows if r["outcome_group"] == name]
                    for name in ["all_success", "all_failure", "mixed"]}
    return {
        "states": len(rows), "valid_states": len(rows), "missing_states": 0,
        "sources": len({r["source_group"] for r in rows}), "tasks": len({r["task"] for r in rows}),
        "no_valid_source_groups": sorted({r["source_group"] for r in declared} - {r["source_group"] for r in rows}),
        "no_valid_tasks": sorted({r["task"] for r in declared} - {r["task"] for r in rows}),
        "near_states": near, "p05": near / len(rows), "primary_classification": classify(near / len(rows)),
        "nine_grid": grid, "nine_grid_range": [min(g["proportion"] for g in grid), max(g["proportion"] for g in grid)],
        "combined_classification": classify(near / len(rows)) if len({g["classification"] for g in grid}) == 1 else "AMBIGUOUS",
        "missing_all_near_or_far_p05": [near / len(rows), near / len(rows)],
        "D_s_quantiles": quantiles([r["D_s"] for r in rows]),
        "r_s_quantiles": quantiles([r["r_s"] for r in rows]),
        "r_s_missing_zero_denominator": sum(r["r_s"] is None for r in rows),
        "near_stationary_states_rms_le_1pct": sum(r["near_stationary"] for r in rows),
        "exact_stationary_equal_states": sum(r["exact_stationary_equal"] for r in rows),
        "g_dir": sum(r["g_dir"] for r in rows) / len(rows),
        "g_mag": sum(r["g_mag"] for r in rows) / len(rows),
        "g_direction_disagreement_steps_quantiles": quantiles([r["g_disagreement_steps"] for r in rows]),
        "close_pair_count_histogram": dict(sorted(Counter(r["close_pair_count"] for r in rows).items())),
        "pattern_counts": {name: sum(r[name] for r in rows) for name in ["four_near", "three_near_one_outlier", "only_gripper_far"]},
        "by_group": {name: {"pair_rms_quantiles_descriptive": quantiles([p[name + "_rms"] for p in pair_values]),
                            "state_max_pair_rms_quantiles": quantiles([r[name + "_max_rms"] for r in rows]),
                            "state_max_single_step_abs_quantiles": quantiles([r[name + "_max_step"] for r in rows])}
                     for name in GROUPS},
        "clipping": {"scalar_changed": sum(r["clip_scalars"] for r in rows), "scalar_total": len(rows) * 4 * 16 * 7,
                     "candidate_changed": sum(r["clip_candidates"] for r in rows), "candidate_total": len(rows) * 4,
                     "changed_by_dimension": np.sum([r["clip_by_dimension"] for r in rows], axis=0).tolist(),
                     "max_abs_change_normalized": max(r["clip_max_normalized"] for r in rows),
                     "raw_D_s_quantiles": quantiles([r["raw_D_s"] for r in rows]),
                     "far_raw_to_near_executed": {str(t): sum(r["raw_D_s"] >= t and r["D_s"] < t for r in rows) for t in [.04, .05, .06]}},
        "outcome_groups": {name: {"states": len(subset), "D_s_quantiles": quantiles([r["D_s"] for r in subset]),
                                 "near_states": sum(r["D_s"] < .05 for r in subset),
                                 "sources": len({r["source_group"] for r in subset}),
                                 "source_state_counts": dict(Counter(r["source_group"] for r in subset))}
                           for name, subset in label_groups.items()},
        "selection_ceiling": {weight: {"random_success": weighted_mean(rows, "random_success", weight),
                                       "oracle_success": weighted_mean(rows, "oracle_success", weight),
                                       "gain_percentage_points": 100 * weighted_mean(rows, "oracle_gain", weight)}
                              for weight in ["state", "source_group", "task"]},
        "success_count_histogram": dict(sorted(Counter(r["k_success"] for r in rows).items())),
        "labels": {"candidates": 4 * len(rows),
                   "success_at_16": sum(sum(r["success_at_16"]) for r in rows),
                   "success_any_first_16": sum(sum(r["success_any_first_16"]) for r in rows),
                   "success_any_branch": sum(r["k_success"] for r in rows),
                   "first_16_vs_final_mismatch": sum(sum(a != b for a, b in zip(r["success_any_first_16"], r["final_success"])) for r in rows),
                   "at_16_vs_final_mismatch": sum(sum(a != b for a, b in zip(r["success_at_16"], r["final_success"])) for r in rows)},
        "consequences": {name: quantiles([r[name] for r in rows]) for name in
                         ["object_max_position_m", "object_max_angle_rad", "contact_different_pairs", "contact_trace_different_pairs"]},
        "far_all_success_with_object_separation_gt_1cm": sum(r["D_s"] >= .05 and r["k_success"] == 4 and r["object_max_position_m"] > .01 for r in rows),
        "close_states_mixed": sum(r["D_s"] < .05 and r["outcome_group"] == "mixed" for r in rows),
    }


def breakdown(rows, field):
    result = {}
    for value in sorted({r[field] for r in rows}, key=str):
        subset = [r for r in rows if r[field] == value]
        result[str(value)] = {"states": len(subset), "near_states": sum(r["D_s"] < .05 for r in subset),
                              "p05": float(np.mean([r["D_s"] < .05 for r in subset])),
                              "D_s_median": float(np.median([r["D_s"] for r in subset])),
                              "mixed_states": sum(r["outcome_group"] == "mixed" for r in subset),
                              "all_success": sum(r["k_success"] == 4 for r in subset),
                              "all_failure": sum(r["k_success"] == 0 for r in subset)}
    return result


def analyze(out):
    start = time.monotonic()
    before = storage()
    assert before["project_apparent_bytes"] + 2 * 2**30 < 256 * 2**30
    assert before["filesystem_free_bytes"] - 2 * 2**30 > 30 * 2**30
    navigation = load(R6 / "directory/path_map.json")
    assert Path(navigation["final_audit"]) == REV / "final_audit"
    candidates = load(REV / "final_audit/candidates.json")
    states = load(REV / "final_audit/states.json")
    sources = load(REV / "final_audit/source_dispositions_80.json")
    identity = load(REV / "collection_identity.json")
    pilot_identity = load(REV / "collect.execution.json")["parent_pilot_identity"]
    audit = load(REV / "final_audit/audit_summary.json")
    assert len(candidates) == 2248 and len(states) == 562 and len(sources) == 80
    assert not any(r["partition"] == "test" or "/test/" in r["raw"]["path"] for r in candidates)
    for name in ["controlled_model.py", "controlled_runtime.py", "controlled_common.py", "controlled_contracts.py"]:
        assert evidence(REPO / name)["sha256"] == audit["runtime_code"]["files"][name]
    config = load(SIM / "controllers/config/osc_pose.json")
    assert config["input_min"] == -1 and config["input_max"] == 1 and config["control_delta"]
    by_state = defaultdict(list)
    for row in candidates:
        by_state[row["state_id"]].append(row)
    results = []
    # Stage 1 reads action fields and identity only. Labels and consequences are joined later.
    for state in sorted(states, key=lambda r: r["state_id"]):
        members = sorted(by_state[state["state_id"]], key=lambda r: r["slot"])
        assert [r["slot"] for r in members] == [0, 1, 2, 3]
        assert set(state["candidate_ids"]) == {r["candidate_id"] for r in members}
        assert all((r["source_group"], r["task"], r["partition"], r["decision_step"]) ==
                   (state["source_group"], state["task"], state["partition"], state["decision_step"]) for r in members)
        assert all(r["starts"] == members[0]["starts"] for r in members)
        raw, executed, seeds = [], [], []
        for member in members:
            with h5py.File(member["raw"]["path"], "r") as h:
                meta = json.loads(h.attrs["metadata"])
                assert (meta["candidate_id"], meta["state_id"], meta["candidate_slot"], meta["source_group"]) == (
                    member["candidate_id"], state["state_id"], member["slot"], state["source_group"])
                assert meta["identity"] == (pilot_identity if member["pilot"] else identity)
                a = h["actions/executed_actions"][:]
                b = h["actions/raw_actions"][:]
                assert a.shape == b.shape == (16, 7) and np.isfinite(a).all() and np.isfinite(b).all()
                assert np.array_equal(a, np.clip(b, -1, 1))
                assert np.array_equal(a, h["actions/full_executed"][:16])
                assert hashlib.sha256(a.tobytes()).hexdigest() == member["action_sha256"]
                raw.append(b)
                executed.append(a)
                seeds.append(meta["seed"])
        raw, executed = np.stack(raw), np.stack(executed)
        rms, maximum, differences = distances(executed)
        raw_rms, _, _ = distances(raw)
        close = rms.max(axis=1) < .05
        pair_details = []
        for p, (i, j) in enumerate(PAIRS):
            pair_details.append({"slots": [i, j], "candidate_ids": [members[i]["candidate_id"], members[j]["candidate_id"]],
                                 **{name + "_rms": float(rms[p, g]) for g, name in enumerate(GROUPS)},
                                 **{name + "_max_step": float(maximum[p, g]) for g, name in enumerate(GROUPS)},
                                 "distance": float(rms[p].max()), "near_05": bool(close[p]),
                                 "gripper_direction_different_steps": int(np.count_nonzero(np.sign(executed[i, :, 6]) != np.sign(executed[j, :, 6]))),
                                 "gripper_max_difference_step_1based": int(np.argmax(np.abs(differences[p, :, 6]))) + 1})
        norm_mean = float(np.mean(np.linalg.norm(executed.reshape(4, -1) / 2, axis=1)))
        pair_norm_mean = float(np.mean(np.linalg.norm(differences.reshape(6, -1), axis=1)))
        triangles = []
        for outlier in range(4):
            inside = [p for p, (i, j) in enumerate(PAIRS) if outlier not in (i, j)]
            outside = [p for p, (i, j) in enumerate(PAIRS) if outlier in (i, j)]
            if close[inside].all() and not close[outside].any():
                triangles.append(outlier)
        clipped = raw != executed
        result = {key: state[key] for key in ["state_id", "source_group", "task", "partition", "decision_step"]}
        result.update({"candidate_ids_slot_order": [r["candidate_id"] for r in members], "seeds": seeds,
                       "raw_paths_slot_order": [r["raw"]["path"] for r in members],
                       "D_s": float(rms.max()), "raw_D_s": float(raw_rms.max()),
                       "r_s": pair_norm_mean / norm_mean if norm_mean else None, "r_s_denominator": norm_mean,
                       "near_stationary": bool(np.sqrt(np.mean((executed / 2)**2, axis=(1, 2))).max() <= .01),
                       "exact_stationary_equal": bool(np.all(executed == 0)),
                       "g_dir": bool(np.all(np.ptp(np.sign(executed[:, :, 6]), axis=0) == 0)),
                       "g_mag": bool(np.all(np.ptp(np.abs(executed[:, :, 6]), axis=0) < .02)),
                       "g_disagreement_steps": int(np.count_nonzero(np.ptp(np.sign(executed[:, :, 6]), axis=0))),
                       "close_pair_count": int(close.sum()), "four_near": bool(close.all()),
                       "three_near_one_outlier": bool(triangles), "outlier_slots": triangles,
                       "only_gripper_far": bool(rms[:, :2].max() < .05 and rms[:, 2].max() >= .05),
                       "clip_scalars": int(clipped.sum()), "clip_candidates": int(clipped.any(axis=(1, 2)).sum()),
                       "clip_by_dimension": clipped.sum(axis=(0, 1)).tolist(),
                       "clip_max_normalized": float(np.abs(raw - executed).max() / 2), "pairs": pair_details,
                       **{name + "_max_rms": float(rms[:, g].max()) for g, name in enumerate(GROUPS)},
                       **{name + "_max_step": float(maximum[:, g].max()) for g, name in enumerate(GROUPS)}})
        assert len(set(seeds)) == 4
        results.append(result)
    action_stage = {name: nine_grid(subset) for name, subset in
                    [("overall", results), ("development", [r for r in results if r["partition"] == "development"])]}
    print("ACTION_STAGE", json.dumps(action_stage), flush=True)
    # Stage 2 joins final labels, short-window labels, object poses, and contact.
    # Only development dual-view t+16 images are read, one state at a time.
    for result in results:
        members = sorted(by_state[result["state_id"]], key=lambda r: r["slot"])
        objects, contacts, contact_traces, at16, first16, finals, first_success, images = [], [], [], [], [], [], [], []
        for member in members:
            with h5py.File(member["raw"]["path"], "r") as h:
                success = h["truth/success"][:]
                assert bool(success.any()) == member["success"]
                objects.append(h["truth/t_plus_16/object_pose"][:])
                contacts.append(h["truth/t_plus_16/finger_contacts"][:])
                contact_traces.append(h["truth/finger_contacts"][:17])
                at16.append(bool(success[15]))
                first16.append(bool(success[:16].any()))
                finals.append(bool(success.any()))
                first_success.append(int(np.flatnonzero(success)[0]) + 1 if success.any() else None)
                if result["partition"] == "development":
                    images.append([h["truth/t_plus_16/" + view + "_image"][:].astype(np.int16) for view in ["primary", "wrist"]])
        for detail, (i, j) in zip(result["pairs"], PAIRS):
            q1, q2 = objects[i][3:], objects[j][3:]
            dot = abs(float(np.dot(q1, q2) / (np.linalg.norm(q1) * np.linalg.norm(q2))))
            detail.update({"mixed_outcome": finals[i] != finals[j],
                           "object_position_m": float(np.linalg.norm(objects[i][:3] - objects[j][:3])),
                           "object_angle_rad": float(2 * np.arccos(np.clip(dot, 0, 1))),
                           "contact_different": bool(np.any(contacts[i] != contacts[j])),
                           "contact_trace_different": bool(np.any(contact_traces[i] != contact_traces[j]))})
            if images:
                for v, view in enumerate(["primary", "wrist"]):
                    image_diff = np.abs(images[i][v] - images[j][v])
                    detail[view + "_mae_uint8"] = float(image_diff.mean())
                    detail[view + "_max_abs_uint8"] = int(image_diff.max())
        k = sum(finals)
        result.update({"k_success": k, "final_success": finals, "success_at_16": at16,
                       "success_any_first_16": first16, "first_success_relative_step": first_success,
                       "outcome_group": "mixed" if 0 < k < 4 else ("all_success" if k == 4 else "all_failure"),
                       "random_success": k / 4, "oracle_success": int(k > 0), "oracle_gain": int(k > 0) - k / 4,
                       "object_pose_at16_slot_order": [x.tolist() for x in objects],
                       "finger_contacts_at16_slot_order": [x.tolist() for x in contacts],
                       "object_max_position_m": max(p["object_position_m"] for p in result["pairs"]),
                       "object_max_angle_rad": max(p["object_angle_rad"] for p in result["pairs"]),
                       "contact_different_pairs": sum(p["contact_different"] for p in result["pairs"]),
                       "contact_trace_different_pairs": sum(p["contact_trace_different"] for p in result["pairs"])})
    dev = [r for r in results if r["partition"] == "development"]
    for subset, expected in [(results, (2248, 2085, 163, 562, 30, 93, 20, 80, 7)),
                             (dev, (564, 520, 44, 141, 7, 22, 5, 20, 5))]:
        mixed = [r for r in subset if r["outcome_group"] == "mixed"]
        successes = sum(r["k_success"] for r in subset)
        actual = (len(subset)*4, successes, len(subset)*4-successes, len(subset), len(mixed),
                  sum(r["k_success"]*(4-r["k_success"]) for r in mixed), len({r["source_group"] for r in mixed}),
                  len({r["source_group"] for r in subset}), len({r["task"] for r in mixed}))
        assert actual == expected, (actual, expected)
    dev_mixed = [r for r in dev if r["outcome_group"] == "mixed"]
    comparisons = []
    for row in dev_mixed:
        different = [p["distance"] for p in row["pairs"] if p["mixed_outcome"]]
        same = [p["distance"] for p in row["pairs"] if not p["mixed_outcome"]]
        comparisons.append({"state_id": row["state_id"], "source_group": row["source_group"], "task": row["task"],
                            "decision_step": row["decision_step"], "D_s": row["D_s"], "k": row["k_success"],
                            "different_outcome_mean_distance": float(np.mean(different)),
                            "same_outcome_mean_distance": float(np.mean(same)),
                            "difference": float(np.mean(different)-np.mean(same)),
                            "pairs": row["pairs"], "final_success": row["final_success"],
                            "success_at_16": row["success_at_16"], "success_any_first_16": row["success_any_first_16"],
                            "first_success_relative_step": row["first_success_relative_step"]})
    references = [R6 / "directory/path_map.json", R6 / "diagnosis_manifest.json", R6 / "shortcut_audit.json",
                  R6 / "short_term_vs_final_label_audit.json", R6 / "public_dataset_field_audit.json",
                  R6 / "public_dataset_review.md", R6 / "public_dataset_protocol_risks.json",
                  REV / "delivery_20261119/DELIVERY.md", REV / "collection_identity.json", REV / "collect.execution.json",
                  REV / "final_audit/candidates.json", REV / "final_audit/states.json",
                  REV / "final_audit/source_dispositions_80.json", REV / "final_audit/audit_summary.json",
                  REV / "final_audit/development_gate.json", ROOT / "qa/model_interface.json",
                  REPO / "controlled_model.py", REPO / "controlled_runtime.py", REPO / "controlled_contracts.py",
                  SIM / "controllers/config/osc_pose.json", SIM / "controllers/osc.py",
                  SIM / "models/grippers/panda_gripper.py", SIM / "robots/single_arm.py",
                  Path("/srv/wam/user/LIBERO-plus/liberoplus/liberoplus/envs/env_wrapper.py")]
    summary = {"run_id": out.name, "created_at_utc": datetime.now(timezone.utc).isoformat(),
               "execution": {"cpu_only": True, "cuda_visible_devices": os.environ["CUDA_VISIBLE_DEVICES"],
                             "formal_test_opened": 0, "environment": os.sys.executable,
                             "numpy": np.__version__, "h5py": h5py.__version__, "seconds": time.monotonic()-start,
                             "max_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss},
               "identity": {"added": identity, "pilot": pilot_identity}, "inputs": [evidence(p) for p in references],
               "control": {"field": "actions/executed_actions", "raw_field": "actions/raw_actions", "shape": [16, 7],
                           "dimensions": ["dx", "dy", "dz", "d_axis_angle_x", "d_axis_angle_y", "d_axis_angle_z", "gripper"],
                           "lower": [-1]*7, "upper": [1]*7, "neutral": [0]*7,
                           "controller_config": config, "gripper_semantics": "negative=open, positive=close, exact zero=hold command; contact measured separately",
                           "r_s": "mean six normalized Frobenius distances / mean four normalized block norms; zero is neutral command",
                           "near_stationary_definition": "max candidate RMS over 16x7 command/full_range <=0.01",
                           "single_step_definition": "maximum absolute normalized coordinate difference over steps, dimensions and pairs",
                           "stage_order": "all action metrics and nine-grid calculated before joining outcome labels"},
               "overall": aggregate(results, sources), "development": aggregate(dev, [r for r in sources if r["partition"] == "development"]),
               "breakdowns": {name: {field: breakdown(rows, field) for field in ["task", "source_group", "decision_step"]}
                              for name, rows in [("overall", results), ("development", dev)]},
               "development_mixed_state_comparisons": comparisons,
               "comparison_summary": {"states": len(comparisons), "mixed_pair_count": 22, "same_pair_count": 20,
                                      "different_gt_same_states": sum(c["difference"] > 0 for c in comparisons),
                                      "state_equal_mean_distance_difference": float(np.mean([c["difference"] for c in comparisons]))},
               "r6_action_slot_audit": load(R6 / "shortcut_audit.json")["numeric_action_associations"],
               "development_gate": {"status": "fail", "mixed_states": [7, 40], "mixed_sources": [5, 16], "mixed_tasks": [5, 8]},
               "resources": {"before": before, "after": storage(), "temporary_files_written": 0,
                             "output_bytes_so_far": sum(p.stat().st_size for p in out.iterdir() if p.is_file())}}
    with (out / "state_table.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(results[0]))
        writer.writeheader()
        for row in results:
            writer.writerow({k: json.dumps(v, ensure_ascii=False, separators=(",", ":")) if isinstance(v, (list, dict)) else v for k, v in row.items()})
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    return summary


def write_hashes(out):
    paths = [out / name for name in ["analyze.py", "state_table.csv", "summary.json", "report.md"]]
    (out / "SHA256SUMS.txt").write_text("".join(f"{evidence(p)['sha256']}  {p.name}\n" for p in paths))


def finalize(out, local_mirror, local_free_bytes):
    """Render from the small computed table. This path never reopens raw data."""
    summary = load(out / "summary.json")
    with (out / "state_table.csv").open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    dev = [r for r in rows if r["partition"] == "development"]
    for name, subset in [("overall", rows), ("development", dev)]:
        section = summary[name]
        section["r_s_denominator_quantiles"] = quantiles([float(r["r_s_denominator"]) for r in subset])
        section["g_dir_count"] = sum(r["g_dir"] == "True" for r in subset)
        section["g_mag_count"] = sum(r["g_mag"] == "True" for r in subset)
        section["gripper_disagreement_exactly_one_step_states"] = sum(int(r["g_disagreement_steps"]) == 1 for r in subset)
        section["clipping"]["scalar_changed_fraction"] = section["clipping"]["scalar_changed"] / section["clipping"]["scalar_total"]
        section["clipping"]["candidate_changed_fraction"] = section["clipping"]["candidate_changed"] / section["clipping"]["candidate_total"]
        section["near_far_outcomes"] = {}
        for near in [True, False]:
            group = [r for r in subset if (float(r["D_s"]) < .05) == near]
            section["near_far_outcomes"]["near" if near else "far"] = {
                "states": len(group), "outcomes": dict(Counter(r["outcome_group"] for r in group)),
                "object_max_position_m_quantiles": quantiles([float(r["object_max_position_m"]) for r in group]),
                "contact_different_states": sum(int(r["contact_different_pairs"]) > 0 for r in group),
                "first_16_contact_trace_different_states": sum(int(r["contact_trace_different_pairs"]) > 0 for r in group)}
    upstream = Path("/srv/wam/code/CureWM/third_party/cosmos-policy")
    trace_files = [upstream / "cosmos_policy/experiments/robot/cosmos_utils.py",
                   upstream / "cosmos_policy/experiments/robot/libero/run_libero_eval.py",
                   upstream / "cosmos_policy/models/policy_text2world_model.py",
                   upstream / "cosmos_policy/_src/imaginaire/utils/misc.py",
                   Path("/srv/wam/code/CureWM/scripts/model_runtime.py")]
    existing = {e["path"] for e in summary["inputs"]}
    summary["inputs"].extend(evidence(p) for p in trace_files if str(p) not in existing)
    summary["sampling_trace"] = {
        "upstream_origin": subprocess.check_output(["git", "-C", str(upstream), "remote", "get-url", "origin"], text=True).strip(),
        "upstream_commit": subprocess.check_output(["git", "-C", str(upstream), "rev-parse", "HEAD"], text=True).strip(),
        "upstream_tracked_diff_stat": subprocess.check_output(["git", "-C", str(upstream), "diff", "--stat"], text=True).strip(),
        "all_states_four_distinct_seeds": True,
        "seed_path": ["controlled_contracts.py:13-17", "controlled_runtime.py:313,351,52-68",
                      "controlled_model.py:45-49", "cosmos_utils.py:883-885,1113-1120",
                      "policy_text2world_model.py:803-812", "misc.py:172-179"],
        "query_cache": "Policy.actions creates per-job monotonically numbered input/output files and invokes the resident worker for every query; text embeddings alone are cached",
        "effective": {"denoising_steps": 5, "randomize_seed": False, "use_variance_scale": False,
                      "chunk_size": 16, "open_loop_steps": 16, "parallel_future_value": False,
                      "guidance_default": 1.5, "stored_task_suite_name": "libero_goal", "actual_suite": "libero_spatial"},
        "task_suite_name_assessment": "Stored config name is inherited from make_cfg. get_action has no task_suite_name reference; dataset statistics use an explicit path, actual environment uses source BDDL and query uses source task language. This name alone does not establish a sampling fault.",
        "most_likely": "Four native samples already occupy a narrow command distribution before execution clipping. Specific sampler setting or checkpoint causation is unproven.",
        "root_cause_established": False}
    summary["frozen_counts_exact"] = {
        "overall": {"sources": 80, "candidates": 2248, "states": 562, "success": 2085, "failure": 163,
                    "mixed_states": 30, "mixed_pairs": 93, "mixed_sources": 20, "mixed_tasks": 7},
        "development": {"sources": 20, "candidates": 564, "states": 141, "success": 520, "failure": 44,
                        "mixed_states": 7, "mixed_pairs": 22, "mixed_sources": 5, "mixed_tasks": 5}}
    summary["examples"] = {
        "fixed_comparison": "state_ca0da09ea5510b186c7f3a85dfcfb569",
        "counterexample_to_physical_equivalence": "state_0045d32c467256da93ce62dd33409940",
        "different_short_consequence_same_final_success": "state_77e17c0bab74b37cb0b802f7af24572d",
        "clipping_far_to_near": "state_4725f0a5ce5ba4b9dd882824809ec9b2"}
    summary["interpretation"] = {
        "action_diagnosis": "COLLAPSED under the stipulated normalized-command screening definition, robust across the nine cells",
        "relation_to_rare_mixed": "Narrow sampled command distribution is a plausible contributor to limited counterfactual coverage. Observational near/far comparisons do not identify its causal share. Most states all succeed and all-failure states concentrate in four sources. Short-window sensitivity and shared continuation both matter.",
        "counterevidence": "29/30 mixed states are close, including all 7 development mixed states. A close development state has 5.38 cm object separation and different contacts at t+16.",
        "noise": "No comparable same-start same-action repeated execution baseline is available. Frame-to-frame motion and branch differences are not noise estimates.",
        "physical_threshold_validated": False,
        "pair_independence": False, "source_independence_of_states": False,
        "nine_grid_is_confidence": False}
    summary["routes"] = {
        "recommended": "zero_new_collection",
        "zero_new_collection": {"question": "At which existing time point do the 7 development mixed states first develop object/contact divergence, and do differing continuation observations or subsequent actions amplify the initial command difference?",
                                "scope": "7 states, 5 sources, 28 recorded candidates, compare mixed and same-outcome pairs within state; use existing truth trajectories and recorded continuation query observations/actions",
                                "cost": {"new_sources": 0, "new_states": 0, "new_candidates": 0, "gpu_hours": 0,
                                         "disk": "small CPU tables only; no new raw trajectories"},
                                "decision": "whether contact-sensitive short-term consequence analysis is credible before spending effort on final-success action ranking",
                                "stop": "After all 7 fixed states are aligned, stop if the failure separation appears only after continuation and pre-continuation physical/contact signatures do not separate outcomes consistently across sources. Do not promote the current final label to a t+16 failure label."},
        "minimal_libero_counterfactual_if_needed": {
            "status": "conditional alternative, not the current recommendation",
            "question": "Does changing only native proposal variance scaling produce meaningfully broader executed commands at the same checkpoint?",
            "one_factor": "use_variance_scale False -> True; same four seeds, observation, checkpoint, denoising steps and continuation rule",
            "minimum": {"existing_sources": 1, "existing_states": 1, "existing_baseline_candidates": 4,
                        "new_candidates": 4, "total_paired_candidates": 8},
            "scope_limit": "This is the smallest within-checkpoint mechanistic falsification, not a population power calculation or evidence of greater task success.",
            "cost": {"gpu_hours": None, "peak_disk_gib": None,
                     "basis": "Four new 16-step candidate queries; optional consequences require four complete remaining-horizon branches. Historical 19.781 device-hours include restoration and 80-source collection and cannot price this contrast reliably."},
            "decision": "whether to consider variance scaling for a later proposal protocol",
            "stop": "Stop after four matched alternative candidates. If translation and rotation remain below 5% and only gripper excursions increase, do not expand on that evidence. A wider command sample alone does not authorize outcome-coverage expansion."},
        "robocasa_text_review": {"same_state_branching": "unknown", "unified_continuation": "unknown", "reliable_restoration": "unknown",
                                 "first_interface_to_check": "the reset-to-state/get-state checkpoint contract, including controller goals, gripper internal action, object state and random state; determine whether a serialized checkpoint is complete",
                                 "cost": {"gpu_hours": 0, "new_binary_downloads": 0},
                                 "decision": "protocol feasibility before benchmark choice", "stop": "Stop a text pre-review if no serializable complete checkpoint contract can be located; lower overall success is insufficient evidence of more within-state mixed outcomes."}}
    summary["public_branch_rollouts"] = {
        "source": str(R6 / "public_dataset_field_audit.json"),
        "reuse": "Existing public branches can be cut to their first 16 actions and corresponding images",
        "label_boundary": "Whole-branch success cannot be interpreted as the effect of those 16 actions under one unified continuation policy",
        "main_data_merged": False, "new_public_binary_downloads": 0}
    if local_free_bytes is not None:
        assert local_free_bytes > 30 * 2**30 + 2 * 2**30
    summary["resources"]["final_project_snapshot"] = storage()
    summary["resources"]["local_mirror_directory"] = local_mirror
    summary["resources"]["local_filesystem_free_bytes_before_sync"] = local_free_bytes
    summary["resources"]["local_mirror_accounting"] = "separate from entire server PROJECT; final artifact byte count below"
    summary["resources"]["output_peak_definition"] = "Only these five final files are written in this run directory. No disk temporary arrays, raw copies, or caches are created. A conservative 64 MiB ceiling includes these files and render rewrites."
    summary["resources"]["run_peak_conservative_upper_bytes"] = 64 * 2**20
    summary["reproduce"] = {
        "command": f"CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 UV_OFFLINE=1 /srv/wam/user/.local/bin/uv run --offline --no-project --python /srv/wam/code/WAMFailureRoutes/.venv/bin/python python -B {out}/analyze.py --out {out}",
        "render_only": "add --finalize-only to reuse state_table.csv and summary.json without reopening HDF5",
        "table": "one CSV row per state; nested arrays contain six pairs and slot-ordered candidates; paired RMS pool quantiles are descriptive, state maxima are the primary independent unit",
        "hash_manifest": "SHA256SUMS.txt covers analyze.py, state_table.csv, summary.json, report.md and excludes itself"}
    summary["execution"]["elapsed_scope"] = "Recorded seconds and max RSS cover raw-field analysis through summary construction, excluding final report rendering and synchronization"
    summary["resources"]["server_final_files_bytes"] = 0
    summary["resources"]["local_mirror_expected_bytes"] = 0
    summary_path = out / "summary.json"
    report = make_report(summary, rows)
    (out / "report.md").write_text(report, encoding="utf-8")
    # Fixed-point byte count accounts for the digits in this summary itself.
    for _ in range(4):
        summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
        write_hashes(out)
        total = sum(p.stat().st_size for p in out.iterdir() if p.is_file())
        summary["resources"]["server_final_files_bytes"] = total
        summary["resources"]["local_mirror_expected_bytes"] = total
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    write_hashes(out)
    assert sum(p.stat().st_size for p in out.iterdir() if p.is_file()) == total
    assert total < 64 * 2**20
    print("FINALIZED", total, flush=True)


def make_report(s, rows):
    overall, dev = s["overall"], s["development"]
    pct = lambda v: f"{100*v:.3f}%"
    lines = [
        f"动作是否太像？按预先给定的执行命令筛查定义，整体 {overall['near_states']}/562（{pct(overall['p05'])}）和 development {dev['near_states']}/141（{pct(dev['p05'])}）的状态四候选都接近，主判定与九格综合均为 COLLAPSED。",
        "这解释了什么？裁剪前已有相似性，使反事实动作覆盖窄成为首选解释之一，但现有近远比较没有识别出它造成了多少异结果缺口，小命令差仍可触发明显物体、接触和最终成败差异。",
        "下一步需要采数据吗？当前推荐零新增采集，先沿现有 development 的 7 个异结果状态追踪首次物体或接触分叉及其后的统一续策略行为。",
        "", "# 四候选执行动作诊断", "", f"运行 ID `{s['run_id']}`。数据日期沿用冻结版本，运行时间采用 UTC。", "",
        "## 数据身份与分母", "",
        "r6 的 `directory/path_map.json` 指向 `revision_20261118/final_audit`。本次以 `candidates.json`、`states.json`、`source_dispositions_80.json` 为合并集合，按来源、state ID、candidate ID、slot 0–3 和 decision step 对齐。原 pilot 134 状态与新增 428 状态分别匹配 `collect.execution.json` 的 parent-pilot 身份和修订身份。脚本第一次只匹配修订身份时停在 pilot，随后修正为这项已有绑定，统计使用全部冻结数据。", "",
        "|范围|来源|候选|完整状态|成功 / 失败|异结果状态 / 无序对 / 来源 / 任务|",
        "|---|---:|---:|---:|---:|---:|",
        "|整体|80|2248|562|2085 / 163|30 / 93 / 20 / 7|",
        "|development|20|564|141|520 / 44|7 / 22 / 5 / 5|", "",
        "以上整数全部精确相符。有效动作分母为 562 和 141，缺失为 0，没有无有效状态的来源或任务，将缺失全算近或全算远的结果相同。正式 test 打开数为 0。development 原门槛 40 状态、16 来源、8 任务，实际 7、5、5，仍为 fail。恢复、文件完整性、slot 和公开数据审计继承 r6 与交付，本次只核对动作字段哈希及运行代码绑定。", "",
        "## 尺度与计算", "",
        "实际运行的 `controlled_model.py`、`controlled_runtime.py`、`controlled_common.py`、`controlled_contracts.py` 哈希与 final audit 相符。`controlled_runtime.py` 的 proposal 队列从 `executed_actions` 开始，逐步传给 `env.step`，读取的 16×7 与 `full_executed[:16]` 精确相等。维度依次为 xyz 平移、xyz 轴角旋转、夹爪。共同前缀、续策略块和 `model_actions` 均有各自字段。", "",
        "LIBERO wrapper 默认 Panda 与 OSC_POSE，控制输入七维范围均为 [-1,1]。平移输出范围为 ±0.05 m，旋转输出范围为 ±0.5 rad，均是控制目标增量尺度。夹爪 `PandaGripper.format_action` 将负号解释为开、正号为合、零为保持内部命令，并依赖内部累积状态。零点作为中性命令可以核实。命令类别与真实物体接触分别统计。", "",
        "每对在相同步、维度相减并除以全量程 2，分别对 16×3 平移、16×3 旋转、16×1 夹爪求 RMS。D_s 取六对和三组中的最大值。最大单步差取对应组各维、各步、各对的最大绝对归一化差。5% 是本次工作阈值，尚无物理等效校准，不能解释为末端位移 5%。", "",
        "r_s 使用同一执行端尺度和零中性点，分子为六对 16×7 Frobenius 距离均值，分母为四块 Frobenius 范数均值。近静止定义为四块中最大的全七维归一化命令 RMS≤1%，这是补充命令统计。全零且相等状态始终保留于 D_s 主分母。", "",
        "## 主判定与九格", "",
        "表内数值是 D_s 小于阈值的状态比例。来源与任务等权先算组内比例再求组均值。九格均为 COLLAPSED，九格范围表达敏感性，不能作为置信度。", "",
        "|阈值|整体 状态等权|整体 来源等权|整体 任务等权|development 状态等权|development 来源等权|development 任务等权|",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for i, threshold in enumerate([4, 5, 6]):
        values = [g["proportion"] for g in overall["nine_grid"][i*3:i*3+3]] + [g["proportion"] for g in dev["nine_grid"][i*3:i*3+3]]
        lines.append(f"|{threshold}%|" + "|".join(pct(v) for v in values) + "|")
    lines += ["", f"整体九格范围 {pct(overall['nine_grid_range'][0])}–{pct(overall['nine_grid_range'][1])}，development 为 {pct(dev['nine_grid_range'][0])}–{pct(dev['nine_grid_range'][1])}，均未跨判定区间。", "",
              "### 分布与动作维度", "",
              "下表先以状态内六对最大组 RMS 汇总。单位均为控制全量程百分比。完整分位数和六对描述性池化分位数见 summary，后者共享状态，不能作为独立重复。", "",
              "|范围 / 指标|Q50|Q90|Q95|Q99|最大|", "|---|---:|---:|---:|---:|---:|"]
    for title, section in [("整体", overall), ("development", dev)]:
        for label, q in [("D_s", section["D_s_quantiles"])] + [(g, section["by_group"][g]["state_max_pair_rms_quantiles"]) for g in GROUPS]:
            lines.append(f"|{title} {label}|" + "|".join(pct(q[k]) for k in ["0.5", "0.9", "0.95", "0.99", "1"]) + "|")
    lines += ["", "|最大单步归一化差|平移|旋转|夹爪|", "|---|---:|---:|---:|"]
    for title, section in [("整体", overall), ("development", dev)]:
        lines.append(f"|{title}|" + "|".join(pct(section["by_group"][g]["state_max_single_step_abs_quantiles"]["1"]) for g in GROUPS) + "|")
    lines += ["", "整体 530 个状态四条都近，19 个满足三条两两近、其余一条与三条全远。剩余 13 个含多簇或更分散的夹爪差。六对接近数直方图为 0对 3 状态、1对 7、2对 3、3对 19、6对 530。development 对应为 1、3、1、7、129。", "",
              "整体全部 32 个 D_s≥5% 状态，以及 development 的全部 12 个，都只有夹爪组越过 5%。平移最大组 RMS 为 4.188%，旋转为 0.480%。整体 g_dir 为 537/562（95.552%），g_mag 为 520/562（92.527%），development 分别为 132/141（93.617%）、127/141（90.071%）。g_mag 要求每个对应时刻四条绝对值极差严格小于 0.02。25 个整体状态存在夹爪开合类别分歧，其中 22 个仅分歧 1 步，development 为 9 个中 8 个仅 1 步。单步分歧最大可达全量程 100%，逐状态表保留了步数和最大差发生时刻。", "",
              f"r_s 整体中位数 {overall['r_s_quantiles']['0.5']:.6f}、Q95 {overall['r_s_quantiles']['0.95']:.6f}，development 中位数 {dev['r_s_quantiles']['0.5']:.6f}。零分母、全零相等、近静止命令状态均为 0。整体分母最小 {overall['r_s_denominator_quantiles']['0']:.3f}、中位 {overall['r_s_denominator_quantiles']['0.5']:.3f}、最大 {overall['r_s_denominator_quantiles']['1']:.3f}，development 为 {dev['r_s_denominator_quantiles']['0']:.3f}、{dev['r_s_denominator_quantiles']['0.5']:.3f}、{dev['r_s_denominator_quantiles']['1']:.3f}。夹爪持续非零命令影响范数，因此主判断使用绝对全量程距离。", "",
              "### 裁剪前后", "",
              "raw_actions 与 executed_actions 使用同一执行端尺度。整体 23993/251776 标量被裁剪（9.530%），2247/2248 候选至少一处被裁剪。development 为 6096/63168（9.650%）、564/564。所有变化均在夹爪维，平移与旋转的裁剪数为 0。最大裁剪改变量占全量程 4.415%，development 3.396%。", "",
              "裁剪前 D_s 中位数仍为 0.3339%，Q95 为 8.439%。裁剪前远、裁剪后近的状态在 4%、5%、6% 阈值下分别为 0、1、0。唯一 5% 跨界为 `state_4725f0a5ce5ba4b9dd882824809ec9b2`，由 5.658% 降为 4.884%，属于 development。由此优先定位到执行端裁剪之前的采样动作分布。raw_actions 已经完成数据尺度反归一化，该对照仍不足以单独区分网络输出与上游动作表示。", "",
              "## 标签联结后的结果", "",
              "|范围 / 结果组|状态|D_s Q50|D_s Q95|D_s 范围|接近状态|来源|", "|---|---:|---:|---:|---|---:|---:|"]
    for title, section in [("整体", overall), ("development", dev)]:
        for group in ["all_success", "all_failure", "mixed"]:
            result = section["outcome_groups"][group]
            q = result["D_s_quantiles"]
            lines.append(f"|{title} {group}|{result['states']}|{pct(q['0.5'])}|{pct(q['0.95'])}|{pct(q['0'])}–{pct(q['1'])}|{result['near_states']}|{result['sources']}|")
    lines += ["", "三组分布大幅重叠。整体近状态异结果率为 29/530（5.472%），远状态为 1/32（3.125%），development 为 7/129（5.426%）和 0/12。现有数据没有呈现动作越远异结果越多的关系，这些非随机近远组也不足以估计多样性的因果效果。整体 31 个全失败状态集中于 4 来源，其中 30 个来自 3 来源，development 全部 9 个全失败都来自 `group_bca90324a093c0b0417ed99a` 的 stove 任务。异结果整体来自 20 来源，每来源最多 3 状态，development 为 5 来源。", "",
              "### 任务、来源与阶段", "",
              "任务短名按原任务中黑碗的位置命名。详细 ID 与来源等权结果见逐状态表和 summary。", "",
              "|物体位置|整体状态|接近状态|接近比例|异结果状态|", "|---|---:|---:|---:|---:|"]
    for task, result in s["breakdowns"]["overall"]["task"].items():
        short = task.removeprefix("pick_up_the_black_bowl_").removesuffix("_and_place_it_on_the_plate")
        lines.append(f"|{short}|{result['states']}|{result['near_states']}|{pct(result['p05'])}|{result['mixed_states']}|")
    lines += ["", "32 个远状态分布于 27 来源，stove 的上述 development 来源占其中 5 个。stove 整体接近率 87.5%，其余任务为 93.1%–97.7%。decision step=0 的 80 个状态全部近，其中 12 个异结果。异结果只出现在 step 0、16、32、48、64，数量依次 12、8、7、2、1。step≥80 的记录中没有异结果，较晚状态的少量夹爪差及全失败来源影响尾部，不能将后段较低接近率解释为更高的选择价值。", "",
              "### development 七个异结果状态的配对比较", "",
              "每对距离仍取三组 RMS 最大值，先在每个状态内分别求异结果对和同结果对均值。22 个异结果对和 20 个同结果对共享 7 状态、5 来源，未作独立样本检验。", "",
              "|state ID|step|k|异结果对均距|同结果对均距|", "|---|---:|---:|---:|---:|"]
    for c in s["development_mixed_state_comparisons"]:
        lines.append(f"|{c['state_id']}|{c['decision_step']}|{c['k']}|{pct(c['different_outcome_mean_distance'])}|{pct(c['same_outcome_mean_distance'])}|")
    lines += ["", "7 状态中 4 个异结果对均距更大，3 个更小。状态等权的均距差仅为全量程 0.0265 个百分点，保留描述性解释。", "",
              "**固定实例** `state_ca0da09ea5510b186c7f3a85dfcfb569`，来源 `group_600d4dd1c1c49e7fb6e23426`，between-plate-and-ramekin 任务，step=0。slot 0–3 seed 为 2120796442、4200372763、3029537830、878549425，最终标签为 [1,1,0,1]。slot0 的 `candidate_bcfa7b19f9d226cc1aacfc45d33c4410` 与 slot2 的 `candidate_dec76c8edf712b955c5d495ceba6443f`，平移/旋转/夹爪 RMS 分别为 1.633864% / 0.123013% / 0.078077%，D_s=1.633864%。异结果对均距 0.997150%，同结果对 0.853754%。t+16 四条物体位姿相同、接触均为 [0,0]，但 slot0/2 双视角 MAE 为 1.3278 / 4.2239（uint8）。四条前 16 步均未成功，成功分支首次成功在相对第 75 步。它支持先追踪后续观测与统一续策略的分叉，当前帧尚不能定位物体失败。", "",
              "**反例** `state_0045d32c467256da93ce62dd33409940`，来源 `group_21e3239e4441066f8f6e8f09`，top-drawer 任务，step=64。slot0 `candidate_3fef5efcb45e8fd8052d98f687a61e7f` 与 slot1 `candidate_221c1a34c9993edc57bd6dd5da6e8aa9` 的三组 RMS 为 0.285212% / 0.103145% / 0.074967%，状态 D_s 仅 0.313158%。t+16 两者物体位置相差 0.053755 m，姿态角差 0.410672 rad，接触分别 [1,1] 与 [0,0]，primary/wrist MAE 为 2.2176 / 12.3600。最终 [1,0,1,1]，成功分支在相对第 71、72、74 步首次成功，前 16 步均未成功。该状态异结果对均距 0.300327% 还略低于同结果对 0.302353%。命令接近足以与明显物理分叉共存，不能据阈值将这些候选合并为等效动作。", "",
              "另一个对照是 development 的 `state_77e17c0bab74b37cb0b802f7af24572d`，next-to-plate，step=48。D_s=25.0000%，夹爪第 3 步出现近全量程开合分歧，t+16 最大物体位置差 1.131 cm，slot1/2 图像 MAE 为 2.9350 / 16.9651，但最终四条都成功，首次成功在相对 42–45 步。整体另有一个远且物体差>1cm的全成功状态，共 2 个。这与统一续策略将多条分支带回成功相符，仍不足以区分后续纠正与原差异本来对成败无关。", "",
              "### t+16 与分支标签", "",
              "|口径|整体成功候选 / 2248|development 成功候选 / 564|", "|---|---:|---:|",
              "|第16步当时成功|259|64|", "|前16步内曾成功|292|71|", "|分支结束前曾成功|2085|520|", "",
              "第16步状态和最终标签不一致为 1826/2248、456/564，前16步曾成功与最终不一致为 1793/2248、449/564。development 七个异结果状态的 28 候选在前16步全部未成功。最终标签覆盖剩余分支，续策略每16步查询同一个冻结策略，并使用由来源与绝对时刻确定的共同外部 seed，观察和实际输出随分支状态变化。", "",
              "整体 t+16 状态内最大物体位置差中位数 0.603 mm，Q95 4.142 mm，最大 53.755 mm，姿态角差中位数 0.002193 rad。整体 530 个近状态中，33 个 t+16 接触不同，136 个前16步接触序列不同，说明细小命令差可传到接触。development 129 个近状态对应为 6 和 32 个。仅 development 读取双视角 t+16 图像，逐对数值留表。相邻帧与分支间差异包含真实运动。缺同起点同动作重复，因此无法给重放噪声 z-score。", "",
              "r6 `shortcut_audit.json` 中动作 L2 与成功关联 AUC 为 0.76049，成功/失败均值为 5.15777/4.72270，slot AUC 为 0.51849。slot 成功数为 130、128、131、131，各141候选。幅度与成败的跨候选关联仍受任务、阶段和来源影响，同状态候选距离是另一统计量。", "",
              "## 最可能的解释与改判条件", "",
              "我最怀疑当前原生采样在同一输入附近已经非常集中，因为平移与旋转在裁剪前后都接近，夹爪裁剪只让一个状态跨过主阈值，r_s 也普遍很小。四个 seed 在每个状态都不同，`seed_for` 包含 slot，`get_action` 将它传给生成器，生成器用该 seed 创建 NumPy RandomState 初始噪声。`Policy.actions` 每次发送新查询并使用独立编号文件，文本 embedding 缓存与动作输出分开。已有 final audit 还绑定了 24260 份实际查询。由此没有发现 seed 被忽略或动作缓存键碰撞的代码证据。", "",
              "实际5步去噪、variance scaling关闭，与本地 NVlabs 官方仓库提交 `18a2accadf4e7a3531e56754102af5a24d2316da` 的评估示例一致，该仓库 tracked diff 为空。模型 `generate_samples_from_batch` 的 guidance 默认值为1.5。ready 配置残留 `task_suite_name=libero_goal`，实际环境、语言与源 BDDL 属 LIBERO-Spatial，`get_action` 没有引用该配置项，统计文件也由显式路径加载。它可作为配置整洁度线索，目前不足以解释候选相似。所有检查均为只读代码与记录核查。", "",
              "因此首选解释是原生候选覆盖窄，加上多数来源和阶段在共同续策略下都能成功，使可排序的最终成败对有限。特定去噪数、variance scale 或 checkpoint 的因果作用尚未建立，无法将任一项称为根因。若后续对既有字段的追踪显示近候选在更多独立来源中稳定跨越接触分界，且最终失败在续策略前已可辨，就应下调普遍相似性作为主要覆盖瓶颈的解释，将重点转向接触敏感性。若代码或查询记录出现相同初始噪声、错配输出或缓存碰撞，则改判为工程问题。当前反例已经限定了把所有近候选视作相同后果的解释。", "",
              "## 现有候选的离线选择上限", "",
              "每状态随机选择成功率 k/4，事后最优为 1[k>0]，逐状态差值再按相同权重汇总。", "",
              "|范围|权重|随机选择成功率|事后最优成功率|最大提升百分点|", "|---|---|---:|---:|---:|"]
    for title, section in [("整体", overall), ("development", dev)]:
        for weight, label in [("state", "状态"), ("source_group", "来源"), ("task", "任务")]:
            value = section["selection_ceiling"][weight]
            lines.append(f"|{title}|{label}|{pct(value['random_success'])}|{pct(value['oracle_success'])}|{value['gain_percentage_points']:.6f}|")
    lines += ["", "整体 k=0、1、2、3、4 的状态数为 31、3、3、24、501，development 为 9、0、1、6、125。整体状态等权提升分子为 9.75 个状态成功概率单位，除以562，development 为2.0除以141。这是已记录四候选相对均匀随机的离线最大空间。实际排序尚无测得收益，相对默认策略的闭环成功率增量也尚未测得。", "",
              "## 三条路线与唯一当前推荐", "",
              "|选择|能改变的决策|最小工作与成本依据|停止条件|", "|---|---|---|---|",
              "|① 零新增采集，当前推荐|现有最终异结果能否支持接触敏感的短期后果问题|固定7个 development 异结果状态、5来源、28条既有候选，按物体/接触第一次分叉，对齐既有续策略查询输入和动作。新增来源/状态/候选均0，GPU小时0，只输出小型CPU表|7状态查完即结束。若分离只在续策略后出现，且前16步签名跨来源不一致，则停止将最终标签用作 t+16 失败监督|",
              "|② 最小 LIBERO 单因素对照，条件备选|variance scaling是否能拓宽同起点执行命令|数学上的最小配对为1个已有来源、1状态，固定原4 seed，与4条已有候选对照4条新候选，只将 use_variance_scale False改为True，共8候选。它只检验该checkpoint机制，不提供总体功效。GPU小时与磁盘峰值未知，历史19.781设备小时混含恢复和完整80来源采集，无法可靠折算|四条匹配候选结束。若平移旋转仍<5%而只增夹爪尖峰，停止据此扩展。命令变宽仍需另证后果覆盖|",
              "|③ RoboCasa 文本预审，条件备选|同状态分支协议可行性|现有证据对同状态分支、统一续策略、可靠恢复均未知。首先查 get-state/reset-to-state 的 checkpoint 契约，是否含控制器goal、夹爪内部命令、物体及随机状态。文本检查GPU小时0，无二进制下载|找不到完整可序列化checkpoint契约则停止预审。整体成功率较低不足以推断同状态异结果更多|", "",
              "推荐①。它用已经存在的可比字段回答下一项决策，且当前最终成功排序的离线上限只有约1.4–1.7个百分点。②仅在未来确需区分采样尺度解释时有机制对照价值，其1来源规模属于最低可辨对照，没有总体代表性保证。③目前先缺协议证据。本次诊断至此结束，未来采样方案是条件备选。", "",
              "公开 branch-rollouts 沿用 r6 已有审计。已有分支可切前16步动作和对应图像，整条轨迹的成败不能直接解释为这16步动作在统一续策略下的效果。公开数据与当前主数据保持分离。", "",
              "## 复算、资源与交付", "",
              "```sh", s["reproduce"]["command"], "```", "",
              "`--finalize-only` 只从现有 summary 和逐状态 CSV 重建报告与哈希清单。标准入口完成两阶段分析后也会生成五件交付。逐状态表中的 JSON 单元格保留slot顺序候选路径、seed、六对RMS、最大单步差、短期标签和后果，方便复算固定实例。", "",
              f"CPU字段分析约 {s['execution']['seconds']/60:.2f} 分钟，Python峰值RSS {s['execution']['max_rss_kib']/1024:.1f} MiB，时间不含报告渲染与同步。CUDA_VISIBLE_DEVICES为空，uv offline，未导入模型或仿真运行时。", "",
              f"整个P在分析前后主快照的apparent大小为 {s['resources']['before']['project_apparent_bytes']/2**30:.3f} GiB，allocated为 {s['resources']['before']['project_allocated_bytes']/2**30:.3f} GiB，父子目录没有相加。最终snapshot见summary，项目上限256 GiB，服务器输出与临时峰值上限2 GiB，本次没有磁盘临时数组，五件产物约4 MiB，保守峰值界64 MiB。服务器写入文件系统始终远高于30 GiB余量。累计写入I/O未专门测量，独立于项目保留量。", "",
              f"本地小型镜像单列为 `{s['resources']['local_mirror_directory']}`，同步前文件系统可用 {s['resources']['local_filesystem_free_bytes_before_sync']/2**30:.1f} GiB，最终字节数由summary单列。SHA256SUMS.txt覆盖另四件产物且排除自身，同步后以该清单逐项核验。", "",
              "### 关键输入引用", "",
              "每项的路径、字节数、SHA-256均完整保存在summary.inputs。以下路径以服务器为准。", ""]
    for item in s["inputs"]:
        lines.append(f"- `{item['path']}`，SHA-256 `{item['sha256']}`。")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--finalize-only", action="store_true")
    parser.add_argument("--local-mirror", default="LOCAL_WORKSPACE/outputs/libero_spatial_action_consequence_20261116/proposal_diversity_cpu/20261120T102100Z")
    parser.add_argument("--local-free-bytes", type=int, default=1406222618624)
    args = parser.parse_args()
    if not args.finalize_only:
        analyze(args.out)
    finalize(args.out, args.local_mirror, args.local_free_bytes)
