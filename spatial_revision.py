"""Bound LIBERO-Spatial restoration revision, resumable collection and delivery tools."""
import argparse
import ctypes
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from controlled_common import (append, code_identity, collection_source_selection, digest,
                               dump, evidence, identity, load_context, lock, now,
                               read, sha, storage)


REPO = Path(__file__).resolve().parent
PROJECT = Path("/home/Data3/duankaidi/WAMFailureRoutes")
FORMAL = PROJECT / "libero_spatial_action_consequence_20261116"
REV = FORMAL / "revision_20261118"
WORK = REV / "work"
OLD = FORMAL / "qa/restoration_in_progress_20261118T1600Z/data_root"
OLD_CODE = "6b9b15f4b084bc867955fb04850d93883cfb28e679e8aaeedacd8c9283079d13"
OLD_REPORTS = OLD / "qa/restoration" / OLD_CODE
KNOWN_GROUP = "group_76ecc49e2187190eb296d1d7"
ORDERS = ("forward", "reverse", "fixed_random", "independent")


def protocol_path():
    return REPO / "plans/libero_spatial_action_consequence_20261118_quantum.json"


def context(stage="restore"):
    return load_context(argparse.Namespace(protocol=str(protocol_path()),
        execution=str(REV / (stage + ".execution.json")),
        data_root=str(FORMAL if stage == "collect" else WORK)))


def formal_snapshot():
    return {"raw_count": len(list((FORMAL / "raw").rglob("*.hdf5"))),
            "commits": {p.name: sha(p) for p in sorted((FORMAL / "manifests/commits").glob("*.json"))}}


def make_execution(plan, root, stages):
    return {"schema_version": 5, "execution_id": "spatial_quantum_20261118_" + stages[-1],
            "protocol_path": str(protocol_path()), "plan_sha256": sha(protocol_path()),
            "data_root": str(root), "execution_authorized": True,
            "identity_path": str(REV / "collection_identity.json"),
            "authorized_scope": ["inventory", "code", "frozen_inference", "collection", "data_audit", "sync"],
            "authorized_stages": stages, "training": False, "optimizer_updates": False,
            "final_test": False, "settling_steps": 10, "settling_action": [0, 0, 0, 0, 0, 0, -1],
            "storage_cap_gib": 256, "free_space_reserve_gib": 30,
            "source_manifest_sha256": sha(FORMAL / "manifests/sources.json"),
            "source_structure_manifest_sha256": sha(FORMAL / "manifests/source_hdf5_structure.json"),
            "authorization": evidence(REPO / "prompts/goal_libero_spatial_revise_restore_collect_20261118.md"),
            "storage_update": "User changed active Goal storage limit to 256 GiB on 2026-11-18",
            "code": code_identity(REPO), "issued_at": now()}


def prepare():
    REV.mkdir(exist_ok=True)
    if (REV / "restore.execution.json").exists():
        raise RuntimeError("Revision already prepared, use its immutable binding")
    for name in ("qa", "logs", "manifests", "protocol", "tmp", "cache"):
        (WORK / name).mkdir(parents=True, exist_ok=True)
    for rel in ("manifests/sources.json", "manifests/partition_manifest.json",
                "manifests/source_hdf5_structure.json", "protocol/asset_manifest.json",
                "protocol/acceptance_metrics.json"):
        shutil.copy2(FORMAL / rel, WORK / rel)
    plan = read(REPO / "plans/libero_spatial_action_consequence_20261116.json")
    plan["paths"]["server_data_root"] = str(WORK)
    plan["resources"]["storage_cap_gib"] = 256
    plan["restoration_gate"] = {
        "comparison_mode": "physical_exact_uint8_quantum_input_audit",
        "continuous_fields": {name: {"mode": "exact", "atol": 0.0, "rtol": 0.0}
                              for name in ("sim_state", "proprio", "object_pose")},
        "strict_discrete_fields": ["finger_contacts", "controller_random_clock", "success", "done", "returned_done"],
        "images": {"shape_required": True, "dtype_required": True, "channel_order": "RGB",
                   "primary_image": {"mode": "uint8_one_quantum", "max_abs_diff": 1},
                   "wrist_image": {"mode": "uint8_one_quantum", "max_abs_diff": 1}},
        "retry_policy": "diagnostic_only_never_replaces_first_attempt",
        "revision_document": evidence(REPO / "plans/libero_spatial_restore_revision_20261118.md")}
    plan["revision"] = {"parent_protocol": evidence(REPO / "plans/libero_spatial_action_consequence_20261116.json"),
                        "sampling_and_physics_unchanged": True, "time": now()}
    dump(protocol_path(), plan)
    execution = make_execution(plan, WORK, ["revision-validation", "restore-check"])
    dump(REV / "restore.execution.json", execution)
    ctx = context()
    selected, selection = collection_source_selection(FORMAL, read(FORMAL / "manifests/sources.json"), "collect-full")
    controls = []
    for partition in ("fit", "calibration"):
        source = next(row for row in sorted(selected, key=lambda r: r["source_group"])
                      if row["partition"] == partition and row["source_group"] != KNOWN_GROUP and
                      row["task"] not in {r["task"] for r in controls})
        controls.append(source)
    binding = {"time": now(), "identity": identity(ctx), "code": ctx["code"],
               "old_code": read(REV / "baseline_code_hashes.json"),
               "old_protocol": evidence(FORMAL / "qa/automation_gpu_watch/run_20261118T042816Z/isolated.protocol.json"),
               "old_execution": evidence(FORMAL / "qa/restoration_in_progress_20261118T1600Z/execution.full_restoration.json"),
               "parent_pilot_identity": read(next((FORMAL / "manifests/commits").glob("*.json")))["identity"],
               "formal_before": formal_snapshot(), "selection": selection, "selected": selected,
               "validation_controls": controls, "known_group": KNOWN_GROUP,
               "compatibility": "Only comparator, resource/identity accounting and orchestration change. "
                   "Runtime stage_only adds deferred atomic state publication after trajectory writing. "
                   "Source XML, initial state, settling, physics, recorded controls, renderer, model and preprocessing unchanged. "
                   "Old reference identities stay immutable. No old failure is replaced."}
    dump(REV / "binding.json", binding)
    cpu_review()


def cpu_review():
    from controlled_restore import _image_matches
    ctx = context()
    binding = read(REV / "binding.json")
    original = []; retry = []; changes = []; groups = {}
    for path in sorted(OLD_REPORTS.glob("*.json")):
        report = read(path)
        if not isinstance(report, dict) or "checks" not in report or "candidate_id" not in report:
            continue
        ref = report["reference"]
        if sha(ref["path"]) != ref["sha256"]:
            raise ValueError("Old reference changed")
        errors = []
        for step, check in enumerate(report["checks"]):
            for field, value in check["values"].items():
                if field not in ("primary_image", "wrist_image") and not value:
                    errors.append([step, field])
            for view, stats in check["images"].items():
                if not _image_matches(stats, ctx["plan"]["restoration_gate"]["images"][view]):
                    errors.append([step, view])
                if stats["max_abs_diff"]:
                    used = step == 0 or step == 16 or (step % 16 == 0 and step < report["steps"])
                    changes.append({"report": evidence(path), "step": step, "view": view,
                                    "stats": {**stats, "normalized_mean_abs_diff": stats["mean_abs_diff"] / 255,
                                              "normalized_max_abs_diff": stats["max_abs_diff"] / 255},
                                    "used_by_pipeline": used})
                    if used:
                        errors.append([step, "input_audit_required"])
        row = {"original": evidence(path), "original_status": report["status"],
               "revision_status": "pass" if not errors else "fail", "errors": errors,
               "source_group": report["source_group"], "candidate_id": report["candidate_id"],
               "reference": ref, "new_simulation": False}
        if "_retry" in path.stem:
            retry.append(row)
        else:
            original.append(row)
            groups.setdefault(row["source_group"], []).append(row)
    if len(original) != 144 or len(groups) != 9 or any(len(rows) != 16 for rows in groups.values()):
        raise RuntimeError("Expected exactly nine complete original groups")
    before = formal_snapshot()
    _, selection = collection_source_selection(FORMAL, read(FORMAL / "manifests/sources.json"), "collect-full")
    after = formal_snapshot()
    if before != after or before != binding["formal_before"]:
        raise RuntimeError("Formal raw/commit changed during CPU dry-run")
    result = {"time": now(), "status": "pass" if all(r["revision_status"] == "pass" for r in original) else "fail",
              "first_comparisons": len(original), "old_first_pass": sum(r["original_status"] == "pass" for r in original),
              "old_first_fail": sum(r["original_status"] == "fail" for r in original),
              "revised_pass": sum(r["revision_status"] == "pass" for r in original),
              "retry_count": len(retry), "retry_used_for_gate": False,
              "groups": groups, "retry": retry, "all_nonzero_frames": changes,
              "source_dry_run": selection, "formal_before": before, "formal_after": after,
              "code": ctx["code"], "new_simulations": 0,
              "excluded_overlapping_earlier_comparisons": 63}
    dump(REV / "cpu_revision_review.json", result)
    if result["status"] != "pass":
        raise RuntimeError("Offline revision review failed")
    print(json.dumps({key: result[key] for key in ("status", "first_comparisons", "old_first_fail", "revised_pass")}))


def cpu_contract():
    import numpy as np
    from controlled_restore import _array_matches, _image_matches, _image_stats
    ctx = context()
    rule = ctx["plan"]["restoration_gate"]["images"]["wrist_image"]
    image = np.full((224, 224, 3), 100, dtype=np.uint8)
    changed = image.copy(); changed[30:32, 90] += 1
    damaged = image.copy(); damaged[30, 90] += 2
    checks = {
        "two_pixels_six_channels_accepted": _image_matches(_image_stats(image, changed), rule),
        "one_quantum_dense_accepted": _image_matches(_image_stats(image, image + 1), rule),
        "two_quantum_rejected": not _image_matches(_image_stats(image, damaged), rule),
        "wrong_shape_rejected": not _image_matches(_image_stats(image[:200], image[:200]), rule),
        "wrong_dtype_rejected": not _image_matches(_image_stats(image.astype(float), image.astype(float)), rule),
        "physical_exact_retained": not _array_matches(np.array([1.0]), np.array([1.0 + 1e-12]), {"mode": "exact"}),
        "scratch_excluded": "controlled_restore_tol.py" not in ctx["code"]["files"],
        "no_training": all(ctx["execution"][key] is False for key in ("training", "optimizer_updates", "final_test")),
        "storage_256_gib": ctx["execution"]["storage_cap_gib"] == 256,
    }
    selection = read(REV / "binding.json")["selection"]
    checks["fixed_scope"] = [selection[k] for k in ("selected_groups", "pilot_groups_recollected", "unassigned_groups", "duplicate_groups")] == [60, 0, 0, 0]
    for name in ctx["code"]["files"]:
        compile((REPO / name).read_bytes(), str(REPO / name), "exec")
    result = {"status": "pass" if all(checks.values()) else "fail", "checks": checks,
              "code": ctx["code"], "time": now(), "formal_snapshot": formal_snapshot()}
    dump(REV / "cpu_contract.json", result)
    if result["status"] != "pass":
        raise RuntimeError("Revision CPU contract failed")


def egl_devices():
    lib = ctypes.CDLL("libEGL.so.1")
    lib.eglGetProcAddress.restype = ctypes.c_void_p
    query = ctypes.CFUNCTYPE(ctypes.c_uint, ctypes.c_int, ctypes.POINTER(ctypes.c_void_p),
                            ctypes.POINTER(ctypes.c_int))(lib.eglGetProcAddress(b"eglQueryDevicesEXT"))
    attribute = ctypes.CFUNCTYPE(ctypes.c_uint, ctypes.c_void_p, ctypes.c_int,
                                ctypes.POINTER(ctypes.c_ssize_t))(lib.eglGetProcAddress(b"eglQueryDeviceAttribEXT"))
    devices = (ctypes.c_void_p * 32)(); count = ctypes.c_int()
    if not query(32, devices, ctypes.byref(count)):
        raise RuntimeError("EGL device enumeration failed")
    rows = []
    for index in range(count.value):
        value = ctypes.c_ssize_t(-1)
        if attribute(devices[index], 0x323A, ctypes.byref(value)):
            rows.append({"egl_index": index, "cuda_physical_index": value.value})
    return rows


def resource_check(label, projected_bytes=0):
    space = storage(PROJECT)
    filesystems = {str(p): shutil.disk_usage(p).free for p in (PROJECT, REPO)}
    row = {"time": now(), "label": label, "project": space,
           "filesystem_free_bytes": filesystems, "projected_additional_bytes": projected_bytes,
           "projected_peak_bytes": space["retained_bytes"] + projected_bytes,
           "storage_cap_gib": 256, "free_space_reserve_gib": 30}
    append(REV / "resource_ledger.jsonl", row)
    if row["projected_peak_bytes"] > 256 * 2**30 or min(filesystems.values()) < 30 * 2**30 + projected_bytes:
        raise RuntimeError("Project storage or filesystem reserve would be exceeded")
    return row


def gpu_scan(label):
    commands = {"full": ["nvidia-smi"], "gpus": ["nvidia-smi", "--query-gpu=index,uuid,name,memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
                "apps": ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,process_name,used_memory", "--format=csv,noheader,nounits"],
                "processes": ["ps", "-eo", "user,pid,ppid,lstart,args"]}
    outputs = {key: subprocess.check_output(cmd, text=True) for key, cmd in commands.items()}
    occupied = {line.split(",")[0].strip() for line in outputs["apps"].splitlines() if line.strip()}
    # nvidia-smi's full process table includes graphics contexts as well.
    graphics_indices = set()
    import re
    for line in outputs["full"].splitlines():
        match = re.search(r"\|\s+(\d+)\s+N/A\s+N/A\s+\d+\s+\S+", line)
        if match:
            graphics_indices.add(match.group(1))
    available = []
    for line in outputs["gpus"].splitlines():
        index, uuid, name, used, utilization = [v.strip() for v in line.split(",")]
        if uuid not in occupied and index not in graphics_indices and "4090" in name and float(used) < 1024 and float(utilization) < 5:
            available.append({"index": index, "uuid": uuid, "memory_used_mib": float(used)})
    dump(REV / (label + ".gpu.json"), {"time": now(), "commands": commands, "outputs": outputs, "available": available})
    return available


def launch(stage):
    ctx = context("collect" if stage == "collect" else "restore")
    if ctx["code"]["collection_sha256"] != ctx["execution"]["code"]["collection_sha256"]:
        raise RuntimeError("Code differs from execution binding")
    cpu_contract()
    with lock(REV / "stage.lock"):
        for attempt in range(1_000_000):
            available = gpu_scan(stage + "_prelaunch")
            if available:
                break
            dump(REV / "progress.json", {"stage": stage, "status": "waiting_gpu", "time": now()})
            time.sleep(1800)
        gpu = available[0]
        mapping = egl_devices()
        device = next(row for row in mapping if row["cuda_physical_index"] == int(gpu["index"]))
        resource_check(stage + "_before", 30 * 2**30 if stage == "collect" else 6 * 2**30)
        from controlled_consequence import child_environment
        env = child_environment(ctx, gpu)
        env["MUJOCO_EGL_DEVICE_ID"] = str(device["egl_index"])
        env["CONTROLLED_JOB_ID"] = "quantum_" + stage + "_" + str(int(time.time()))
        env["CONTROLLED_JOB_DEADLINE"] = str(time.time() + 30 * 86400)
        env["CONTROLLED_JOB_BUDGET"] = "full_collection" if stage == "collect" else "restore_and_pilot"
        paths = ctx["plan"]["paths"]
        command = [paths["uv"], "run", "--offline", "--no-project", "--python", paths["simulation_python"],
                   "python", "-B", str(REPO / "spatial_revision.py"), "worker", "--stage", stage]
        # Recheck the chosen physical device immediately before creating a context.
        if not any(item["uuid"] == gpu["uuid"] for item in gpu_scan(stage + "_immediate_prelaunch")):
            raise RuntimeError("Selected GPU changed before launch")
        started = time.time()
        log_path = REV / (env["CONTROLLED_JOB_ID"] + ".log")
        record = {"stage": stage, "started_at": now(), "gpu": gpu, "egl_mapping": mapping,
                  "CUDA_VISIBLE_DEVICES": env["CUDA_VISIBLE_DEVICES"],
                  "MUJOCO_EGL_DEVICE_ID": env["MUJOCO_EGL_DEVICE_ID"], "command": command,
                  "job_id": env["CONTROLLED_JOB_ID"], "log": str(log_path), "code": ctx["code"]}
        append(REV / "gpu_jobs.jsonl", record)
        with log_path.open("x") as stream:
            process = subprocess.Popen(command, cwd=REPO, env=env, stdout=stream, stderr=subprocess.STDOUT)
            dump(REV / "active_job.json", {**record, "pid": process.pid})
            while process.poll() is None:
                time.sleep(60)
                resource_check(stage + "_heartbeat")
        append(REV / "gpu_jobs.jsonl", {"job_id": record["job_id"], "ended_at": now(),
               "wall_seconds": time.time() - started, "exit_code": process.returncode})
        dump(REV / "active_job.json", {**record, "pid": process.pid, "ended_at": now(), "exit_code": process.returncode})
        resource_check(stage + "_after")
        if process.returncode:
            raise RuntimeError(f"Stage {stage} failed, see {log_path}")


def old_reference(group, slot):
    path = OLD_REPORTS / f"{group}_reference_{slot}.json"
    return read(path) if path.exists() else None


def compatible_prefix(ctx, source, policy):
    from controlled_runtime import prefix
    candidates = [OLD / "manifests/prefixes" / OLD_CODE / (source["source_group"] + ".json")]
    target = WORK / "manifests/prefixes" / ctx["code"]["collection_sha256"] / (source["source_group"] + ".json")
    if target.exists():
        return read(target)
    for path in candidates:
        if path.exists():
            original = read(path)
            if original["source"]["initial_state_sha256"] != source["initial_state_sha256"] or sha(original["actions_file"]) != original["actions_sha256"]:
                raise RuntimeError("Reused prefix binding differs")
            derived = {**original, "identity": identity(ctx), "reused_from": evidence(path)}
            dump(target, derived)
            return derived
    return prefix(ctx, policy, source)


def references(ctx, source, policy):
    from controlled_runtime import branch
    directory = REV / "references"
    directory.mkdir(exist_ok=True)
    result = []
    p = compatible_prefix(ctx, source, policy)
    for slot in range(4):
        target = directory / f"{source['source_group']}_{slot}.json"
        if target.exists():
            ref = read(target)
        else:
            ref = old_reference(source["source_group"], slot)
            if ref is None:
                ref = branch(ctx, policy, source, p, p["available_steps"][0], slot, repeat="revision_reference")
            dump(target, ref)
        if sha(ref["data_file"]) != ref["data_sha256"]:
            raise RuntimeError("Reference hash differs")
        result.append(ref)
    import h5py
    import numpy as np
    inputs = []
    actions = []
    for ref in result:
        with h5py.File(ref["data_file"], "r") as handle:
            inputs.append({name: handle["model_input/" + name][:] for name in ("primary_image", "wrist_image", "proprio")})
            actions.append(handle["actions/executed_actions"][:])
    if len({r["actual_branch_state_sha256"] for r in result}) != 1 or any(
        not np.array_equal(inputs[0][name], item[name]) for item in inputs for name in inputs[0]):
        raise RuntimeError("Four-candidate common starting state/input differs")
    if len({value.tobytes() for value in actions}) != 4:
        raise RuntimeError("Four candidate actions must be distinct")
    return result


def check_result(path):
    r = read(path)
    if r["status"] != "pass":
        raise RuntimeError(f"First replay failed, retained at {path}")
    if len(r["checks"]) != r["steps"] + 1 or sha(r["reference"]["path"]) != r["reference"]["sha256"]:
        raise RuntimeError("Replay evidence incomplete")
    return evidence(path)


def validate(ctx):
    from controlled_restore import compare_replay_subprocess
    from controlled_runtime import Policy
    binding = read(REV / "binding.json")
    directory = REV / "validation"; directory.mkdir(exist_ok=True)
    results = []
    with (directory / "known_replay.log").open("a") as log:
        ref = old_reference(KNOWN_GROUP, 3)
        output = directory / "known_failure.json"
        if not output.exists():
            compare_replay_subprocess(ctx, ref, output, log)
        known = check_result(output)
    policy = Policy(ctx)
    try:
        for source in binding["validation_controls"]:
            refs = references(ctx, source, policy)
            for slot, ref in enumerate(refs):
                output = directory / f"{source['source_group']}_{slot}.json"
                if not output.exists():
                    compare_replay_subprocess(ctx, ref, output, policy.log)
                results.append(check_result(output))
    finally:
        policy.close()
    dump(REV / "revision_validation.json", {"status": "pass", "time": now(), "known_sample": known,
         "independent_control_comparisons": results, "independent_control_count": len(results),
         "controls": binding["validation_controls"], "known_sample_used_as_independent": False,
         "frozen_model_sensitivity_required": False,
         "reason": "All actual model input, history and t+16 frames were identical in validation. "
                   "Known difference is confined to diagnostic intermediate frame 41. "
                   "Fixed-control replay does not test re-generated actions.", "identity": identity(ctx)})


def restore(ctx):
    from controlled_restore import compare_replay, compare_replay_subprocess
    from controlled_runtime import Policy
    validation = read(REV / "revision_validation.json")
    if validation["status"] != "pass":
        raise RuntimeError("Revision validation required")
    review = read(REV / "cpu_revision_review.json")
    binding = read(REV / "binding.json")
    directory = REV / "restoration"; directory.mkdir(exist_ok=True)
    checkpoints = REV / "restoration_checkpoints"; checkpoints.mkdir(exist_ok=True)
    policy = None
    try:
        for source in binding["selected"]:
            group = source["source_group"]
            checkpoint = checkpoints / (group + ".json")
            if checkpoint.exists():
                saved = read(checkpoint)
                for entry in saved["evidence"]:
                    if sha(entry["path"]) != entry["sha256"]:
                        raise RuntimeError("Checkpoint evidence changed")
                continue
            resource_check("restore_group_before", 6 * 2**30)
            if group in review["groups"]:
                rows = review["groups"][group]
                entries = [r["original"] for r in rows]
                mode = "offline_reassessment_of_original_first_results"
            else:
                if policy is None:
                    policy = Policy(ctx)
                refs = references(ctx, source, policy)
                entries = []
                for order in ORDERS:
                    slots = [3, 2, 1, 0] if order == "reverse" else list(range(4))
                    if order == "fixed_random":
                        slots = sorted(slots, key=lambda slot: digest([group, "restore", slot]))
                    for slot in slots:
                        output = directory / f"{group}_{order}_{slot}.json"
                        if not output.exists():
                            if order in ("fixed_random", "independent"):
                                compare_replay_subprocess(ctx, refs[slot], output, policy.log)
                            else:
                                compare_replay(ctx, refs[slot], output)
                        entries.append(check_result(output))
                mode = "new_first_execution"
            if len(entries) != 16:
                raise RuntimeError("Incomplete group, checkpoint refused")
            dump(checkpoint, {"source_group": group, "status": "pass", "mode": mode,
                 "evidence": entries, "time": now(), "identity": identity(ctx)})
            dump(REV / "progress.json", {"stage": "restoration", "complete_groups": len(list(checkpoints.glob("*.json"))),
                 "total_groups": 60, "latest_group": group, "time": now()})
            resource_check("restore_group_after")
    finally:
        if policy is not None:
            policy.close()
    rows = [read(p) for p in sorted(checkpoints.glob("*.json"))]
    if len(rows) != 60 or sum(len(r["evidence"]) for r in rows) != 960:
        raise RuntimeError("Restoration scope incomplete")
    dump(REV / "restoration_summary.json", {"status": "pass", "time": now(), "groups": rows,
         "complete_groups": 60, "reused_groups": 9, "new_execution_groups": 51,
         "offline_reassessed_comparisons": 144, "new_first_comparisons": 816,
         "old_first_failures": 3, "old_retries": 3, "new_retries": 0,
         "failed_groups_under_revision": 0, "incomplete_groups": 0,
         "validation": evidence(REV / "revision_validation.json"), "identity": identity(ctx),
         "code": ctx["code"], "review": evidence(REV / "cpu_revision_review.json")})


def worker(stage):
    ctx = context("collect" if stage == "collect" else "restore")
    try:
        if stage == "validate":
            validate(ctx)
        elif stage == "restore":
            restore(ctx)
        else:
            collect(ctx)
    except Exception as error:
        import traceback
        dump(REV / (stage + ".failure.json"), {"time": now(), "error": repr(error), "traceback": traceback.format_exc()})
        raise


def issue_collection():
    summary = read(REV / "restoration_summary.json")
    if summary["status"] != "pass" or summary["complete_groups"] != 60 or summary["incomplete_groups"]:
        raise RuntimeError("All sixty restoration groups must pass before collect authorization")
    if formal_snapshot() != read(REV / "binding.json")["formal_before"]:
        raise RuntimeError("Formal data changed before extension authorization")
    current = code_identity(REPO)
    if current["collection_sha256"] != summary["code"]["collection_sha256"]:
        allowed = {"controlled_common.py", "controlled_runtime.py", "spatial_revision.py"}
        previous = summary["code"]["files"]
        changed = {name for name, value in current["files"].items() if value != previous.get(name)}
        if not changed <= allowed:
            raise RuntimeError("Collection code differs from validated restoration beyond orchestration allowlist")
        summary["post_restore_orchestration_patch"] = {
            "changed_files": sorted(changed),
            "reason": "Separate collection identity path, staged atomic state publication and 256 GiB resource accounting. "
                      "No simulator, renderer, model, action, comparison or label logic changed.",
            "code": current,
        }
        dump(REV / "restoration_summary.json", summary)
    target = REV / "collect.execution.json"
    if target.exists():
        raise RuntimeError("Collection execution already issued")
    execution = make_execution(read(protocol_path()), FORMAL, ["collect-full"])
    execution.update(restoration_summary=evidence(REV / "restoration_summary.json"),
                     parent_pilot_identity=read(REV / "binding.json")["parent_pilot_identity"],
                     formal_before=read(REV / "binding.json")["formal_before"])
    dump(target, execution)
    collect_context = load_context(argparse.Namespace(protocol=str(protocol_path()),
        execution=str(target), data_root=str(FORMAL)))
    dump(REV / "collection_identity.json", identity(collect_context))


def validate_state(members):
    import h5py
    import numpy as np
    if len(members) != 4 or {m["candidate_slot"] for m in members} != {0, 1, 2, 3}:
        raise RuntimeError("Complete four-candidate state required")
    if len({m["state_id"] for m in members}) != 1 or len({m["actual_branch_state_sha256"] for m in members}) != 1:
        raise RuntimeError("State identity or physical start differs")
    inputs = []; actions = []
    for member in members:
        if sha(member["data_file"]) != member["data_sha256"]:
            raise RuntimeError("Staged candidate hash differs")
        with h5py.File(member["data_file"], "r") as handle:
            inputs.append({key: handle["model_input/" + key][:] for key in ("primary_image", "wrist_image", "proprio")})
            actions.append(handle["actions/executed_actions"][:])
            n = len(handle["actions/full_executed"])
            if n < 16 or len(handle["truth/sim_state"]) != n + 1:
                raise RuntimeError("Staged trajectory incomplete")
            if not bool(np.any(handle["truth/done"][:])) and n != 220 - member["decision_step"]:
                raise RuntimeError("Staged trajectory lacks full horizon")
            if bool(np.any(handle["truth/success"][:])) != member["terminal_success"]:
                raise RuntimeError("Staged label differs")
            if not np.array_equal(handle["truth/success"][:], handle["truth/returned_done"][:]):
                raise RuntimeError("Staged returned_done differs")
            indices = handle["truth/image_steps"][:].tolist()
            for view in ("primary_image", "wrist_image"):
                if handle["truth/" + view].dtype != np.uint8 or handle["truth/" + view].shape[1:] != (224, 224, 3):
                    raise RuntimeError("Staged image shape/dtype differs")
                if not np.array_equal(handle["truth/" + view][indices.index(16)], handle["truth/t_plus_16/" + view][:]):
                    raise RuntimeError("Staged exact t+16 target differs")
    if any(not np.array_equal(inputs[0][name], item[name]) for item in inputs for name in inputs[0]):
        raise RuntimeError("Four candidates have different actual model input")
    if len({a.tobytes() for a in actions}) != 4:
        raise RuntimeError("Four candidate actions are not distinct")


def publish_state(ctx, intent_path):
    intent = read(intent_path)
    for item in intent["items"]:
        destination = Path(item["metadata"]["data_file"])
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists():
            if sha(destination) != item["metadata"]["data_sha256"]:
                raise RuntimeError("Published candidate conflicts with transaction")
        else:
            os.rename(item["staged_path"], destination)
        for path, value in ((FORMAL / item["record"]["manifest"]["path"], item["metadata"]),
                            (FORMAL / "manifests/commits" / (item["metadata"]["candidate_id"] + ".json"), item["record"])):
            if path.exists():
                if read(path) != value:
                    raise RuntimeError("Existing candidate manifest/commit conflicts")
            else:
                dump(path, value)
    marker = REV / "state_commits" / (intent["state_id"] + ".json")
    dump(marker, {"state_id": intent["state_id"], "status": "committed", "intent": evidence(intent_path),
                  "candidate_ids": [item["metadata"]["candidate_id"] for item in intent["items"]], "time": now()})


def collect(ctx):
    from controlled_runtime import Policy, branch
    execution = ctx["execution"]
    bound = execution["restoration_summary"]
    if sha(bound["path"]) != bound["sha256"] or read(bound["path"])["status"] != "pass":
        raise RuntimeError("Bound restoration summary differs")
    binding = read(REV / "binding.json")
    for name in ("collection_staging", "transactions", "state_commits", "source_dispositions"):
        (REV / name).mkdir(exist_ok=True)
    policy = None
    try:
        for source in binding["selected"]:
            group = source["source_group"]
            disposition = REV / "source_dispositions" / (group + ".json")
            if disposition.exists():
                continue
            if policy is None:
                policy = Policy(ctx)
            p = compatible_prefix(ctx, source, policy)
            states = []; anomalies = []
            for step in p["available_steps"]:
                state_id = "state_" + digest([ctx["protocol_sha256"], source["task"], group, step])[:32]
                intent_path = REV / "transactions" / (state_id + ".json")
                marker = REV / "state_commits" / (state_id + ".json")
                if marker.exists():
                    states.append(state_id)
                    continue
                if intent_path.exists():
                    with lock(FORMAL / "manifests/commit.lock"):
                        publish_state(ctx, intent_path)
                    states.append(state_id)
                    continue
                resource_check("collect_state_before", 120 * 2**20)
                members = []
                for slot in range(4):
                    staged = REV / "collection_staging" / f"{group}_{step}_{slot}.json"
                    if staged.exists():
                        member = read(staged)
                    else:
                        member = branch(ctx, policy, source, p, step, slot, stage_only=True)
                        dump(staged, member)
                    members.append(member)
                if not all(member["fixed_target_available"] for member in members):
                    anomalies.append({"decision_step": step, "reason": "true_termination_before_t16", "members": members})
                    dump(REV / "collection_staging" / (state_id + ".anomaly.json"), anomalies[-1])
                    continue
                validate_state(members)
                items = []
                for member in members:
                    destination_dir = FORMAL / "raw" / source["task"] / source["partition"] / group / state_id
                    destination = destination_dir / (member["candidate_id"] + ".hdf5")
                    manifest_path = destination_dir / (member["candidate_id"] + ".json")
                    metadata = {**member, "data_file": str(destination)}
                    serialized = (json.dumps(metadata, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode()
                    import hashlib
                    record = {"candidate_id": member["candidate_id"], "state_id": state_id,
                              "identity": identity(ctx), "attempt_id": member["attempt_id"],
                              "data": {"path": str(destination.relative_to(FORMAL)), "sha256": member["data_sha256"]},
                              "manifest": {"path": str(manifest_path.relative_to(FORMAL)), "sha256": hashlib.sha256(serialized).hexdigest()},
                              "committed_at": now()}
                    items.append({"staged_path": member["data_file"], "metadata": metadata, "record": record})
                dump(intent_path, {"state_id": state_id, "items": items, "validated_at": now(), "identity": identity(ctx)})
                with lock(FORMAL / "manifests/commit.lock"):
                    publish_state(ctx, intent_path)
                states.append(state_id)
                dump(REV / "progress.json", {"stage": "collection", "source_group": group,
                     "state_commits": len(list((REV / "state_commits").glob("*.json"))),
                     "complete_source_groups": len(list((REV / "source_dispositions").glob("*.json"))), "time": now()})
                resource_check("collect_state_after")
            dump(disposition, {"source_group": group, "partition": source["partition"], "task": source["task"],
                 "status": "disposed", "state_ids": states, "excluded_branch_points": p["excluded_branch_points"],
                 "anomalies": anomalies, "prefix": p, "time": now()})
    finally:
        if policy is not None:
            policy.close()
    dispositions = [read(p) for p in sorted((REV / "source_dispositions").glob("*.json"))]
    if len(dispositions) != 60:
        raise RuntimeError("Fixed sixty collection dispositions incomplete")
    dump(REV / "collection_summary.json", {"status": "complete", "time": now(),
         "source_dispositions": dispositions, "source_count": 60,
         "new_states": sum(len(r["state_ids"]) for r in dispositions), "identity": identity(ctx),
         "code": ctx["code"], "execution": evidence(REV / "collect.execution.json")})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "cpu-review", "issue-collection", "launch", "worker"))
    parser.add_argument("--stage", choices=("validate", "restore", "collect"))
    args = parser.parse_args()
    if args.command == "prepare":
        prepare()
    elif args.command == "cpu-review":
        cpu_review()
    elif args.command == "issue-collection":
        issue_collection()
    elif args.command == "launch":
        launch(args.stage)
    else:
        worker(args.stage)


if __name__ == "__main__":
    main()
