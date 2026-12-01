"""Fresh-environment restoration proof using full independent trajectory comparisons."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid

from controlled_common import (digest, dump, evidence, identity, normalize_source_row, now,
                               protocol_seed, read, sha, target_body_name)


def _array_matches(actual, expected, rule):
    import numpy as np
    if actual.shape != expected.shape or actual.dtype != expected.dtype:
        return False
    if rule.get("mode") == "exact":
        return bool(np.array_equal(actual, expected))
    return bool(np.allclose(actual, expected, rtol=float(rule.get("rtol", 0.0)),
                            atol=float(rule.get("atol", 0.0)), equal_nan=False))


def _image_stats(actual, expected):
    import numpy as np
    stats = {
        "shape_equal": list(actual.shape) == list(expected.shape),
        "dtype_equal": str(actual.dtype) == str(expected.dtype),
        "actual_shape": list(actual.shape),
        "expected_shape": list(expected.shape),
        "actual_dtype": str(actual.dtype),
        "expected_dtype": str(expected.dtype),
        "channel_order": "RGB",
        "channel_order_equal": actual.ndim >= 3 and actual.shape[-1] == 3 and expected.ndim >= 3 and expected.shape[-1] == 3,
    }
    if not stats["shape_equal"] or not stats["dtype_equal"]:
        stats.update(max_abs_diff=None, mean_abs_diff=None, unequal_pixel_fraction=None,
                     unequal_channel_count=None)
        return stats
    delta = np.abs(actual.astype(np.int16) - expected.astype(np.int16))
    unequal = delta != 0
    unequal_pixels = np.any(unequal, axis=-1) if delta.ndim >= 3 else unequal
    stats.update(
        max_abs_diff=int(delta.max()) if delta.size else 0,
        mean_abs_diff=float(delta.mean()) if delta.size else 0.0,
        normalized_max_abs_diff=float(delta.max()) / 255 if delta.size else 0.0,
        normalized_mean_abs_diff=float(delta.mean()) / 255 if delta.size else 0.0,
        unequal_pixel_fraction=float(np.mean(unequal_pixels)) if unequal_pixels.size else 0.0,
        unequal_channel_count=int(np.count_nonzero(unequal)),
    )
    return stats


def _image_matches(stats, rule):
    if not all(stats.get(key, False) for key in ("shape_equal", "dtype_equal", "channel_order_equal")):
        return False
    if rule.get("mode") == "uint8_one_quantum":
        return (stats["actual_shape"] == stats["expected_shape"] == [224, 224, 3] and
                stats["actual_dtype"] == stats["expected_dtype"] == "uint8" and
                stats["max_abs_diff"] <= 1)
    return (stats["max_abs_diff"] <= int(rule["max_abs_diff"]) and
            stats["mean_abs_diff"] <= float(rule["mean_abs_diff"]) and
            stats["unequal_pixel_fraction"] <= float(rule["unequal_pixel_fraction"]) and
            stats["unequal_channel_count"] <= int(rule["unequal_channel_count"]))


def _restoration_gate(context):
    gate = context["plan"].get("restoration_gate")
    if gate is None:
        return {
            "continuous_fields": {name: {"mode": "exact", "atol": 0.0, "rtol": 0.0}
                                   for name in ("sim_state", "proprio", "object_pose")},
            "images": {"primary_image": {"max_abs_diff": 0, "mean_abs_diff": 0.0,
                                           "unequal_pixel_fraction": 0.0, "unequal_channel_count": 0},
                       "wrist_image": {"max_abs_diff": 0, "mean_abs_diff": 0.0,
                                        "unequal_pixel_fraction": 0.0, "unequal_channel_count": 0}},
            "comparison_mode": "exact_images_legacy",
        }
    return gate


def compare_replay(context, reference, output):
    import h5py
    import numpy as np
    from controlled_runtime import capture, physical_mapping, refreshed_observation, replay_start
    source, prefix, step = reference["source"], reference["prefix"], reference["decision_step"]
    env, obs, _, _ = replay_start(context, source, prefix, step)
    comparisons = []
    first_mismatch = None
    gate = _restoration_gate(context)
    continuous = gate.get("continuous_fields", {})
    image_rules = gate.get("images", {})
    differences = []
    try:
        body, contacts = physical_mapping(env, target_body_name(source))
        with h5py.File(reference["data_file"], "r") as handle:
            controls = handle["actions/full_executed"][:]
            if not np.array_equal(handle["truth/image_steps"][:], np.arange(len(controls) + 1)):
                raise ValueError("Restore reference must retain every dual-camera frame")
            for index in range(len(controls) + 1):
                current = capture(env, obs, body, contacts)
                physical_fields = ("sim_state", "proprio", "object_pose", "finger_contacts")
                values = {
                    name: _array_matches(current[name], handle["truth/" + name][index],
                                         continuous.get(name, {"mode": "exact"}))
                    for name in physical_fields
                }
                image_stats = {
                    name: _image_stats(current[name], handle["truth/" + name][index])
                    for name in ("primary_image", "wrist_image")
                }
                values.update({name: _image_matches(image_stats[name], image_rules[name])
                               for name in ("primary_image", "wrist_image")})
                if gate.get("comparison_mode") == "physical_exact_uint8_quantum_input_audit":
                    for name, stats in image_stats.items():
                        if stats["max_abs_diff"]:
                            pair_path = Path(output).with_name(Path(output).stem + f"_{index}_{name}.npz")
                            np.savez_compressed(pair_path, actual=current[name],
                                                expected=handle["truth/" + name][index])
                            used = index == 0 or index == 16 or (index % 16 == 0 and index < len(controls))
                            differences.append({"relative_step": index, "view": name,
                                                "used_by_pipeline": used, "stats": stats,
                                                "pair": evidence(pair_path)})
                            # A changed model-visible/target frame needs a separate
                            # preprocessing or sensitivity proof before acceptance.
                            if used:
                                values[name + "_input_audit_required"] = False
                saved_controller = handle["truth/controller_json"][index]
                if isinstance(saved_controller, bytes):
                    saved_controller = saved_controller.decode()
                values["controller_random_clock"] = current["controller_json"] == saved_controller
                if index > 0:
                    values["success"] = bool(env.check_success()) == bool(handle["truth/success"][index - 1])
                    values["done"] = bool(env.env.done) == bool(handle["truth/done"][index - 1])
                    values["returned_done"] = bool(returned_done) == bool(handle["truth/returned_done"][index - 1])
                values["actions_replayed"] = True
                comparisons.append({"values": values, "images": image_stats})
                if not all(values.values()) and first_mismatch is None:
                    first_mismatch = {"relative_step": index, "fields": [name for name, value in values.items() if not value]}
                    first_mismatch["image_differences"] = {
                        name: image_stats[name] for name in ("primary_image", "wrist_image")
                        if name in first_mismatch["fields"]
                    }
                if index < len(controls):
                    obs, _, returned_done, _ = env.step(controls[index].tolist())
                    obs = refreshed_observation(env)
            result = {"status": "pass" if first_mismatch is None else "fail", "first_mismatch": first_mismatch,
                      "candidate_id": reference["candidate_id"], "state_id": reference["state_id"],
                      "source_group": reference["source_group"], "reference": evidence(reference["data_file"]),
                      "steps": len(controls), "checks": comparisons, "process_id": os.getpid(),
                      "policy_replay_rule": "execute recorded controls; strict physical/controller/label checks plus frozen image envelope",
                      "restoration_gate": gate, "image_differences": differences}
    finally:
        env.close()
    dump(output, result)
    return result


def compare_replay_subprocess(context, reference, output, policy_log):
    """Run an order-sensitive replay in a fresh interpreter and EGL context."""
    request = output.with_name(output.stem + "_request.json")
    dump(request, reference)
    subprocess.run(["nvidia-smi"], check=True, stdout=policy_log)
    command = [context["plan"]["paths"]["uv"], "run", "--offline", "--no-project", "--python",
               context["plan"]["paths"]["simulation_python"], "python", "-B", __file__,
               "--protocol", context["protocol_path"], "--execution", context["execution_path"],
               "--data-root", str(context["root"]), "--reference", str(request),
               "--output", str(output)]
    log = output.with_suffix("." + uuid.uuid4().hex + ".log")
    try:
        with log.open("x") as stream:
            subprocess.run(command, check=True, stdout=stream, stderr=subprocess.STDOUT)
    except subprocess.CalledProcessError:
        if not output.exists():
            raise
    result = read(output)
    if result["reference"]["sha256"] != sha(reference["data_file"]):
        raise ValueError("Restoration replay reference hash conflict")
    return result


def run(context, sources, phase="pilot"):
    import numpy as np
    from controlled_runtime import Policy, branch, prefix, replay_start, observation
    from controlled_contracts import seed_for
    root = context["root"]
    result_name = "restoration_full.json" if phase == "full" else "restoration.json"
    directory = root / "qa/restoration" / context["code"]["collection_sha256"]
    directory.mkdir(parents=True, exist_ok=True)
    run_result = directory / ("run_result_" + uuid.uuid4().hex + ".json")
    if phase == "full":
        from controlled_common import collection_source_selection
        selected, selection = collection_source_selection(root, sources, "collect-full")
        if selection["selected_groups"] != 60 or selection["unassigned_groups"] or selection["pilot_groups_recollected"]:
            raise RuntimeError("Full restoration must cover exactly the remaining 60 formal groups")
        selected = [normalize_source_row(row) for row in selected]
    else:
        selected = [normalize_source_row(row) for row in sources["rows"] if row["pilot"]]
    if phase == "engineering":
        selected = []
        for task in context["plan"]["research_scope"]["core_tasks"][:2]:
            selected.append(next(row for row in sources["rows"]
                                 if row["task"] == task and row["pilot"]))
    if phase == "engineering":
        return run_engineering(context, selected)
    # The first eight complete branches cover one source from each task. Further
    # source-wise checks run only after their measured budget projection fits.
    ordered = []
    for task in context["plan"]["research_scope"]["core_tasks"]:
        ordered.append(next(row for row in selected if row["task"] == task))
    ordered += [row for row in selected if row not in ordered]
    policy = Policy(context)
    references = []
    reports = []
    started = time.time()
    try:
        for source in ordered:
            p = prefix(context, policy, source)
            if not p["available_steps"]:
                reports.append({"source_group": source["source_group"], "status": "excluded_no_available_branch"})
                continue
            step = p["available_steps"][0]
            # Repeat one proposal before executing consequences, independent of labels.
            env, obs, _, _ = replay_start(context, source, p, step)
            try:
                seed = seed_for(protocol_seed(context), source["source_group"], step, 0)
                a = policy.actions(observation(obs), source["task"].replace("_", " "), seed)
                b = policy.actions(observation(obs), source["task"].replace("_", " "), seed)
                deterministic = all(np.array_equal(a[key], b[key]) for key in a)
                dump(directory / (source["source_group"] + "_policy_repeat.json"),
                     {"same_input_same_seed_equal": deterministic, "seed": seed, "time": now()})
                if not deterministic:
                    raise RuntimeError("Frozen model identical-input sampling is nondeterministic")
            finally:
                env.close()
            group_refs = []
            for slot in range(4):
                reference_path = directory / f"{source['source_group']}_reference_{slot}.json"
                if reference_path.exists():
                    reference = read(reference_path)
                    if reference["identity"] != identity(context) or sha(reference["data_file"]) != reference["data_sha256"]:
                        raise ValueError("Restoration reference identity/hash conflict")
                else:
                    reference = branch(context, policy, source, p, step, slot, repeat="restoration_reference")
                    dump(reference_path, reference)
                if not reference["fixed_target_available"]:
                    raise RuntimeError("Restoration reference lacks complete sixteen-step window")
                group_refs.append(reference)
                references.append(reference)
                dump(directory / "references.json", references)
            orders = {"forward": [0, 1, 2, 3], "reverse": [3, 2, 1, 0],
                      "fixed_random": sorted(range(4), key=lambda slot: digest([source["source_group"], "restore", slot]))}
            for order, slots in orders.items():
                for slot in slots:
                    output = directory / f"{source['source_group']}_{order}_{slot}.json"
                    original_failure = None
                    retry_diagnostic = None
                    if output.exists():
                        result = read(output)
                        if result["reference"]["sha256"] != sha(group_refs[slot]["data_file"]):
                            raise ValueError("Restoration replay reference hash conflict")
                    elif order == "fixed_random":
                        result = compare_replay_subprocess(context, group_refs[slot], output, policy.log)
                    else:
                        result = compare_replay(context, group_refs[slot], output)
                    first_result = result
                    if first_result["status"] != "pass":
                        original_failure = evidence(output)
                        retry_output = directory / f"{source['source_group']}_{order}_{slot}_retry.json"
                        try:
                            retry_result = compare_replay_subprocess(context, group_refs[slot], retry_output, policy.log)
                            retry_diagnostic = evidence(retry_output)
                            retry_diagnostic["status"] = retry_result["status"]
                        except Exception as error:
                            retry_diagnostic = {"path": str(retry_output), "error": repr(error)}
                    report = {"order": order, **{key: first_result[key] for key in
                                    ("status", "candidate_id", "state_id", "source_group", "steps", "first_mismatch")},
                                    "evidence": evidence(output)}
                    if original_failure is not None:
                        report["original_failure"] = original_failure
                        report["retry_diagnostic"] = retry_diagnostic
                    reports.append(report)
                    dump(directory / "comparisons.json", reports)
            for slot, reference in enumerate(group_refs):
                request = directory / f"{source['source_group']}_independent_{slot}_request.json"
                output = directory / f"{source['source_group']}_independent_{slot}.json"
                dump(request, reference)
                subprocess.run(["nvidia-smi"], check=True, stdout=policy.log)
                command = [context["plan"]["paths"]["uv"], "run", "--offline", "--no-project", "--python",
                           context["plan"]["paths"]["simulation_python"], "python", "-B", __file__,
                           "--protocol", context["protocol_path"], "--execution", context["execution_path"],
                           "--data-root", str(root), "--reference", str(request), "--output", str(output)]
                original_failure = None
                retry_diagnostic = None
                if not output.exists():
                    try:
                        with (output.with_suffix("." + uuid.uuid4().hex + ".log")).open("x") as log:
                            subprocess.run(command, check=True, stdout=log, stderr=subprocess.STDOUT)
                    except subprocess.CalledProcessError:
                        if not output.exists():
                            raise
                first_result = read(output)
                if first_result["status"] != "pass":
                    original_failure = evidence(output)
                    retry_output = directory / f"{source['source_group']}_independent_{slot}_retry.json"
                    try:
                        with (retry_output.with_suffix("." + uuid.uuid4().hex + ".log")).open("x") as log:
                            subprocess.run([*command[:-1], str(retry_output)], check=True,
                                           stdout=log, stderr=subprocess.STDOUT)
                    except subprocess.CalledProcessError:
                        if not retry_output.exists():
                            raise
                    retry_result = read(retry_output)
                    retry_diagnostic = evidence(retry_output)
                    retry_diagnostic["status"] = retry_result["status"]
                if first_result["reference"]["sha256"] != sha(reference["data_file"]):
                    raise ValueError("Independent process reference hash conflict")
                report = {"order": "independent_process", **{key: first_result[key] for key in
                               ("status", "candidate_id", "state_id", "source_group", "steps", "first_mismatch")},
                                "evidence": evidence(output)}
                if original_failure is not None:
                    report["original_failure"] = original_failure
                    report["retry_diagnostic"] = retry_diagnostic
                reports.append(report)
                dump(directory / "comparisons.json", reports)
            dump(directory / "references.json", references)
            dump(directory / "comparisons.json", reports)
            if any(r["status"] == "fail" for r in reports):
                raise RuntimeError("Fresh environment replay failed restoration comparison")
            if len(references) == 8:
                elapsed = time.time() - started
                total_bytes = sum(Path(r["data_file"]).stat().st_size for r in references)
                seconds_per = sum(r["seconds"] for r in references) / 8
                estimate = {"complete_measured_branches": 8, "reference_seconds": sum(r["seconds"] for r in references),
                            "restore_wall_seconds": elapsed, "reference_bytes": total_bytes,
                            "seconds_per_branch": seconds_per, "bytes_per_branch": total_bytes / 8,
                            "estimated_remaining_restore_seconds": elapsed * (len(selected) / 2 - 1),
                            "estimated_all_source_restore_seconds": elapsed * 40,
                            "estimated_remaining_pilot_seconds": seconds_per * 256,
                            "estimated_remaining_full_seconds": seconds_per * 1280,
                            "estimated_raw_full_bytes": total_bytes / 8 * 1280,
                            "method": "eight complete full-policy branches, restoration repeats separately counted"}
                dump(root / "qa/timing_probe.json", estimate)
                from controlled_common import resource_summary
                summary = resource_summary(context)
                # GPU hours are intentionally unbounded in this revision. Storage
                # and per-job timestamps remain the stopping controls.
        dump(root / "qa" / result_name, {"status": "pass", "identity": identity(context),
             "verified_source_groups": len(selected), "complete_reference_branches": len(references),
             "verified_source_group_ids": [row["source_group"] for row in selected],
             "method": "fresh_environment_each_branch", "comparisons": reports,
             "snapshot_optimization": "unused", "time": now()})
        dump(directory / "stage_result.json", read(root / "qa" / result_name))
        dump(run_result, read(root / "qa" / result_name))
    except Exception as error:
        dump(root / "qa" / result_name, {"status": "fail", "identity": identity(context),
             "complete_reference_branches": len(references), "comparisons": reports,
             "references": references, "error": repr(error), "time": now()})
        dump(run_result, read(root / "qa" / result_name))
        raise
    finally:
        policy.close()


def run_engineering(context, selected):
    """Run exactly two states and eight formal branches before any pilot work."""
    import numpy as np
    from controlled_runtime import Policy, branch, observation, prefix, replay_start
    from controlled_contracts import seed_for

    root = context["root"]
    output_dir = root / "qa/engineering" / context["code"]["collection_sha256"]
    output_dir.mkdir(parents=True, exist_ok=True)
    policy = Policy(context)
    records = []
    independent_records = []
    try:
        for source in selected:
            prefix_record = prefix(context, policy, source)
            if not prefix_record["available_steps"]:
                raise RuntimeError(f"Engineering source has no eligible decision step: {source['source_group']}")
            step = prefix_record["available_steps"][0]
            env, obs, _, _ = replay_start(context, source, prefix_record, step)
            try:
                seed = seed_for(protocol_seed(context), source["source_group"], step, 0)
                first = policy.actions(observation(obs), source["task"].replace("_", " "), seed)
                second = policy.actions(observation(obs), source["task"].replace("_", " "), seed)
                if not all(np.array_equal(first[key], second[key]) for key in first):
                    raise RuntimeError("Frozen model identical-input inference is not deterministic")
            finally:
                env.close()

            references = []
            for slot in range(4):
                reference = branch(context, policy, source, prefix_record, step, slot,
                                   repeat="engineering", retain_all_images=True)
                if not reference["fixed_target_available"]:
                    raise RuntimeError("Engineering branch lacks its complete sixteen-step window")
                references.append(reference)
                records.append({"task": source["task"], "source_group": source["source_group"],
                                "decision_step": step, "candidate_slot": slot,
                                "candidate_id": reference["candidate_id"],
                                "data_sha256": reference["data_sha256"]})

            orders = {
                "forward": [0, 1, 2, 3],
                "reverse": [3, 2, 1, 0],
                "fixed_random": sorted(range(4), key=lambda slot: digest([source["source_group"], "engineering", slot])),
            }
            for order, slots in orders.items():
                for slot in slots:
                    result_path = output_dir / f"{source['source_group']}_{order}_{slot}.json"
                    if order == "fixed_random":
                        result = compare_replay_subprocess(context, references[slot], result_path, policy.log)
                    else:
                        result = compare_replay(context, references[slot], result_path)
                    if result["status"] != "pass":
                        raise RuntimeError(f"Engineering restoration failed: {result_path}")
                    records.append({"order": order, "candidate_slot": slot,
                                    "status": result["status"], "evidence": evidence(result_path)})

            for slot, reference in enumerate(references):
                request = output_dir / f"{source['source_group']}_independent_{slot}_request.json"
                result_path = output_dir / f"{source['source_group']}_independent_{slot}.json"
                dump(request, reference)
                subprocess.run(["nvidia-smi"], check=True, stdout=policy.log)
                command = [context["plan"]["paths"]["uv"], "run", "--offline", "--no-project", "--python",
                           context["plan"]["paths"]["simulation_python"], "python", "-B", __file__,
                           "--protocol", context["protocol_path"], "--execution", context["execution_path"],
                           "--data-root", str(root), "--reference", str(request), "--output", str(result_path)]
                with (result_path.with_suffix("." + uuid.uuid4().hex + ".log")).open("x") as log:
                    subprocess.run(command, check=True, stdout=log, stderr=subprocess.STDOUT)
                result = read(result_path)
                if result["status"] != "pass":
                    raise RuntimeError(f"Independent engineering restoration failed: {result_path}")
                independent_records.append({"candidate_slot": slot, "status": result["status"],
                                            "evidence": evidence(result_path)})

        gate = {
            "status": "pass",
            "identity": identity(context),
            "scope": "two pilot fit source groups from two different tasks, four formal candidates each",
            "formal_branch_count": len([r for r in records if "candidate_id" in r]),
            "source_groups": [row["source_group"] for row in selected],
            "tasks": [row["task"] for row in selected],
            "restoration_orders": ["forward", "reverse", "fixed_random", "independent_process"],
            "formal_branches": records,
            "independent_process_checks": independent_records,
            "model_inference": {"frozen": True, "optimizer_updates": 0, "same_input_same_seed_checked": True},
            "pilot_unlocked": False,
            "time": now(),
        }
        if gate["formal_branch_count"] != 8 or len(set(gate["tasks"])) != 2:
            raise RuntimeError("Engineering gate did not produce exactly two states and eight formal branches")
        dump(root / "qa/small_sample_gate.json", gate)
    except Exception as error:
        dump(root / "qa/small_sample_gate.json", {"status": "fail", "identity": identity(context),
             "formal_branches": records, "independent_process_checks": independent_records,
             "error": repr(error), "time": now()})
        raise
    finally:
        policy.close()


def main():
    from controlled_common import load_context
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", required=True)
    parser.add_argument("--execution", required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--reference", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    result = compare_replay(load_context(args), read(args.reference), args.output)
    if result["status"] != "pass":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
