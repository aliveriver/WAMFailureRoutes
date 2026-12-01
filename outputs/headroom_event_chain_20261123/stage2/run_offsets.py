"""Run exactly one preregistered phase with a verified card and a durable checkpoint."""
import argparse
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import h5py
import numpy as np

from common import block_sha, cell, frozen_inputs, read_json, seed_for, sha, write_json
from generate_offset_manifest import offset_blocks
from gpu_preflight import device_mapping, require_headroom, snapshot, storage
from physical_checks import PHYSICAL, check_physical, compare_prefix, exact, load_trace
from validate_stage2_complete import inventory, manifest_rows, offset_metadata, phase_sets, require_cells, verify_native, verify_offset

REPO = Path("/home/duankaidi/expierence/WAMFailureRoutes")
CAP_SECONDS = 25 * 3600
CELL_PEAK_BYTES = 32 * 2 ** 20
GPU_PEAK_MIB = 10240
GPU_SPARE_MIB = 3072


def now():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def simulate(runtime, context, policy, chain, manifest, row, protocol_sha, native, recal):
    key = cell(row)
    state, slot, repetition = key
    path = chain / row["expected_path"]
    temporary = path.with_name(path.stem + ".partial.hdf5")
    sidecar = path.with_suffix(".json")
    if any(candidate.exists() for candidate in (path, temporary, sidecar)):
        raise FileExistsError(f"refusing to overwrite offset cell {key}: {path}")
    started = time.monotonic()
    source_path = Path(row["source_hdf5"])
    if sha(source_path) != row["source_hdf5_sha256"]:
        raise ValueError(f"native source changed for {key}: {source_path}")
    with h5py.File(source_path, "r") as original:
        original_meta = json.loads(original.attrs["metadata"])
    with np.load(chain / row["source_npz"], allow_pickle=False) as handle:
        native_block = handle["executed_actions"]
    block = offset_blocks(native_block, manifest["kappa_per_axis"] if recal else None)[slot]
    if block_sha(native_block) != row["source_block_sha256"] or block_sha(block) != row["block_sha256"]:
        raise ValueError(f"action block mismatch for {key}: {row['source_npz']}, {path}")
    if any(original_meta[field] != row[field] for field in ("state_id", "decision_step", "source_group", "candidate_id", "partition")):
        raise ValueError(f"native source metadata mismatch for {key}: {source_path}")
    source, prefix = original_meta["source"], original_meta["prefix"]
    if sha(Path(prefix["actions_file"])) != prefix["actions_sha256"]:
        raise ValueError(f"frozen prefix SHA mismatch for {key}: {prefix['actions_file']}")
    decision = row["decision_step"]
    env, obs, replay, provenance = runtime.replay_start(context, source, prefix, decision)
    try:
        body, contacts = runtime.physical_mapping(env, runtime.target_body_name(source))
        initial = runtime.capture(env, obs, body, contacts)
        robot = env.env.robots[0]
        base_rotation = env.sim.data.get_body_xmat(robot.robot_model.root_body).reshape(3, 3).copy()
        with h5py.File(native, "r") as reference:
            for name in PHYSICAL:
                observed = initial[name]
                expected = reference[f"truth/{name}"][0]
                if name == "controller_json":
                    equal = observed.encode("utf-8") == expected
                else:
                    equal = exact(np.asarray(observed), np.asarray(expected))
                if not equal:
                    raise ValueError(f"failed to restore {name} at frame 0 for {key}: {path}, reference {native}")
            if not exact(replay, reference["actions/prefix"][:]):
                raise ValueError(f"restored prefix actions differ for {key}: {path}, reference {native}")

        trace = [initial]
        controls, success, done, returned, queries = [], [], [], [], []
        horizon = context["plan"]["collection"]["episode_limit"] - decision
        if horizon != 220 - decision or horizon <= 16:
            raise ValueError(f"unexpected horizon for {key}: {horizon}, {path}")
        queue = block
        for relative in range(horizon):
            if relative >= 16 and relative % 16 == 0:
                absolute = decision + relative
                seed = seed_for(row["source_group"], decision, absolute, repetition)
                queue = policy.actions(runtime.observation(obs), row["task"].replace("_", " "), seed)["executed_actions"]
                if queue.shape != (16, 7) or not np.isfinite(queue).all() or np.max(abs(queue)) > 1:
                    raise ValueError(f"invalid continuation block at {absolute} for {key}: {path}")
                queries.append({"absolute_step": absolute, "seed": seed})
            action = queue[relative % 16]
            obs, _, returned_done, _ = env.step(action.tolist())
            obs = runtime.refreshed_observation(env)
            controls.append(action)
            success.append(bool(env.check_success()))
            done.append(bool(env.env.done))
            returned.append(bool(returned_done))
            trace.append(runtime.capture(env, obs, body, contacts))
            if done[-1]:
                raise ValueError(f"true termination before frozen horizon at {relative + 1} for {key}: {path}")
    finally:
        env.close()

    metadata = {**{name: row[name] for name in ("candidate_id", "state_id", "task", "source_group", "partition", "decision_step",
                                               "offset_slot", "repetition", "block_sha256", "native_slot0_reference")},
                "candidate_slot": 0, "repeat_id": path.stem, "source_demo": source["source_demo"],
                "seed": queries[0]["seed"], "proposal_seed": original_meta["seed"],
                "protocol_sha256": original_meta["protocol_sha256"], "stage2_protocol_sha256": protocol_sha,
                "identity": original_meta["identity"], "attempt_id": os.environ["CONTROLLED_JOB_ID"],
                "family": "structured_offset", "severity": "not_applicable", "restoration": "fresh_environment_exact_prefix_replay",
                "prefix_actions_file": prefix["actions_file"], "prefix_actions_sha256": prefix["actions_sha256"],
                "xml_provenance": provenance, "restore_frame0_equal": True,
                "robot_base_to_world_rotation": base_rotation.tolist(), "terminal_success": bool(any(success)),
                "steps": horizon, "fixed_target_available": True, "termination": "horizon",
                "first_success_relative_step": next((step for step, value in enumerate(success, 1) if value), None),
                "continuation": queries, "seconds": time.monotonic() - started, "storage_cap_gib": 256.0,
                "image_policy": "default frames only; physical fields every step"}
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(temporary, "x") as handle:
        handle.attrs["metadata"] = json.dumps(metadata, allow_nan=False)
        model = handle.create_group("model_input")
        for name in ("primary_image", "wrist_image", "proprio"):
            model.create_dataset(name, data=initial[name])
        model.create_dataset("actions", data=block.astype("float32"))
        actions = handle.create_group("actions")
        actions.create_dataset("executed_actions", data=block)
        actions.create_dataset("full_executed", data=np.stack(controls))
        actions.create_dataset("prefix", data=replay)
        truth = handle.create_group("truth")
        for name in PHYSICAL:
            frames = [frame[name] for frame in trace]
            if name == "controller_json":
                truth.create_dataset(name, data=frames, dtype=h5py.string_dtype("utf-8"), compression="gzip")
            else:
                truth.create_dataset(name, data=np.stack(frames), compression="gzip")
        for name, values in (("success", success), ("done", done), ("returned_done", returned)):
            truth.create_dataset(name, data=np.asarray(values, dtype=bool))
        truth.attrs["done_semantics"] = "done=robosuite env.done; returned_done=LIBERO step flag"
        image_steps = sorted(set(range(17)) | set(range(16, horizon + 1, 16)) | {horizon})
        truth.create_dataset("image_steps", data=image_steps)
        for name in ("primary_image", "wrist_image"):
            truth.create_dataset(name, data=np.stack([trace[step][name] for step in image_steps]), compression="gzip")
        future = truth.create_group("t_plus_16")
        for name in ("primary_image", "wrist_image", "proprio", "object_pose", "finger_contacts", "sim_state"):
            future.create_dataset(name, data=trace[16][name])
        handle.flush()
    with temporary.open("rb") as stream:
        os.fsync(stream.fileno())
    temporary.replace(path)
    evidence = {"data_file": str(path), "data_sha256": sha(path), "bytes": path.stat().st_size}
    write_json(sidecar, {**metadata, **evidence})
    loaded_key, loaded = offset_metadata(path)
    if loaded_key != key:
        raise ValueError(f"written key is {loaded_key}, expected {key}: {path}")
    verify_offset(path, row, protocol_sha, loaded)
    load_trace(path)
    if repetition > 1:
        first = path.parent.parent / "r1" / f"{row['candidate_id']}_off{slot}_rep1.hdf5"
        mismatches = compare_prefix(first, path)
        if mismatches:
            raise ValueError(f"nondeterministic block prefix {key}: {first}, {path}: {mismatches}")
    return {"cell": list(key), "file": row["expected_path"], "bytes": evidence["bytes"],
            "sha256": evidence["data_sha256"], "elapsed_seconds": time.monotonic() - started,
            "seed": metadata["seed"], "steps": horizon, "restore_frame0_equal": True}


def require_upstream(stage2, phase, recal, digest, phases, paths, index):
    letters = ("B", "C", "D", "E")
    past = letters[:letters.index(phase)]
    require_cells(set().union(*(phases[part] for part in past)), paths, index, exact=True)
    for part in past:
        suffix = "_recal" if part == "B" and recal else ""
        checkpoint = read_json(stage2 / "checkpoints" / f"{part}{suffix}.json")
        if checkpoint["status"] != "completed" or checkpoint["protocol_sha256"] != digest:
            raise ValueError(f"phase {phase} requires phase {part} checkpoint under the same frozen protocol")
        recorded = {tuple(row["cell"]): row for row in checkpoint["cells"]}
        if recorded.keys() != phases[part]:
            raise ValueError(f"upstream checkpoint does not match the frozen {part} set")
        for key, row in recorded.items():
            sidecar = read_json(paths[key].with_suffix(".json"))
            if (row["sha256"], row["bytes"], row["file"]) != (sidecar["data_sha256"], sidecar["bytes"], index[key]["expected_path"]):
                raise ValueError(f"upstream checkpoint differs for {key}: {paths[key]}")
    if phase != "B":
        physical = read_json(stage2 / ("physical_B_recal.json" if recal else "physical_B.json"))
        if physical["status"] != "pass" or physical["protocol_sha256"] != digest:
            raise ValueError(f"phase {phase} not authorized without passing B")
    if phase in ("D", "E"):
        screen = read_json(stage2 / "screening.json")
        if screen["status"] != "screening_pass" or screen["S1"] or screen["S2"] or screen["protocol_sha256"] != digest:
            raise ValueError(f"phase {phase} not authorized by the C screen")
    if phase == "E":
        gate = read_json(stage2 / "gate.json")
        if not gate["final"] or not gate["G1_prime"]["pass"] or gate["design"]["protocol_sha256"] != digest:
            raise ValueError("phase E requires complete D and G1′ pass")


def run_phase(chain, phase, index_gpu, recal):
    stage2 = chain / "stage2"
    protocol, manifest, digest = frozen_inputs(chain, recal)
    for name, expected in protocol["runtime_sha256"].items():
        file = REPO / name
        if sha(file) != expected:
            raise ValueError(f"simulation runtime changed: {file}")
    index = manifest_rows(chain, manifest)
    phases = phase_sets(manifest, index)
    paths = inventory(chain, manifest, index, digest, digest=True)
    require_upstream(stage2, phase, recal, digest, phases, paths, index)
    if phase == "B" and recal:
        first = read_json(stage2 / "physical_B.json")
        if first["status"] != "displacement_outside_window" or first["outcomes_inspected"]:
            raise ValueError("κ recalibration permitted only after a physical-only displacement failure")
    run_name = "B_recal" if phase == "B" and recal else phase
    checkpoint_dir = stage2 / "checkpoints"
    checkpoint_dir.mkdir(exist_ok=True)
    checkpoint_path = checkpoint_dir / f"{run_name}.json"
    if checkpoint_path.exists():
        raise FileExistsError(f"refusing to rerun an attempted phase: {checkpoint_path}")
    records = [read_json(path) for path in sorted(checkpoint_dir.glob("*.json"))]
    prior = protocol["historical_gpu_allowance_seconds"] + sum(row["gpu_budget_seconds"] for row in records)
    available = CAP_SECONDS - prior
    if available < 180:
        raise ValueError(f"insufficient GPU budget for {phase}: {available:.1f} seconds")
    planned = phases[phase]
    if phase == "E":
        measured = read_json(checkpoint_dir / "D.json")["cells"]
        seconds_per_step = float(np.percentile([row["elapsed_seconds"] / row["steps"] for row in measured], 90))
        forecast = 180 + seconds_per_step * sum(220 - index[key]["decision_step"] for key in planned)
        if forecast + 120 > available:
            raise ValueError(f"optional E exceeds the conservative GPU projection: {forecast:.1f}s vs {available:.1f}s remaining")
    state_order = {state: number for number, state in enumerate(sum(manifest["layers"].values(), []))}
    ordered = sorted(planned, key=lambda key: (state_order[key[0]], key[2], key[1]))
    capacity = storage(chain.parent, CELL_PEAK_BYTES * len(planned))
    if not capacity["pass"]:
        raise RuntimeError(f"planned batch {phase} exceeds the storage envelope: {capacity}")
    native = {(state, rep): verify_native(chain, index[state, 0, rep]) for state, rep in sorted({(key[0], key[2]) for key in planned})}
    sys.path[:0] = [str(REPO), str(chain / "stage1")]
    import controlled_runtime as runtime
    import stage1_context

    context = stage1_context.build_context()
    work = stage2 / "worker" / run_name
    work.mkdir(parents=True)
    (work / "logs").mkdir()
    (work / "qa").mkdir()
    context = {**context, "root": work}
    os.environ["CONTROLLED_JOB_ID"] = f"headroom_stage2_v2_{run_name}"
    started = time.monotonic()
    preflight = snapshot(index_gpu)
    checkpoint = {"phase": phase, "name": run_name, "status": "starting", "protocol_sha256": digest,
                  "count_before": len(paths), "new_expected": len(planned), "cells": [], "started_at": now(),
                  "storage_before": capacity, "gpu_preflight": preflight, "gpu_budget_seconds": 0.,
                  "budget_used_before_seconds": prior, "gpu_limit_seconds": CAP_SECONDS, "gpu_samples": []}
    write_json(checkpoint_path, checkpoint)

    def deadline(_signal, _frame):
        raise TimeoutError("stage2 GPU budget exhausted before the next commit")

    signal.signal(signal.SIGALRM, deadline)
    signal.setitimer(signal.ITIMER_REAL, available - 120)
    worker = None
    try:
        checkpoint["device_mapping"] = device_mapping(index_gpu, preflight, GPU_PEAK_MIB, GPU_SPARE_MIB)
        checkpoint["status"] = "running"
        checkpoint["gpu_budget_seconds"] = time.monotonic() - started
        write_json(checkpoint_path, checkpoint)
        worker = runtime.Policy.__new__(runtime.Policy)
        runtime.Policy.__init__(worker, context)
        sample_at = 0.
        for key in ordered:
            if time.monotonic() - sample_at >= 60:
                selected = snapshot(index_gpu)
                card = selected["selected"]
                worker_pids = {os.getpid(), worker.process.pid}
                managed = subprocess.check_output(["ps", "-e", "-o", "pid=,ppid="], text=True)
                parent_of = {int(pid): int(parent) for pid, parent in map(str.split, managed.splitlines())}
                descendants = worker_pids
                while True:
                    subtree = descendants | {pid for pid, parent in parent_of.items() if parent in descendants}
                    if subtree == descendants:
                        break
                    descendants = subtree
                new_processes = set(selected["preexisting_pids"]) - descendants - set(preflight["preexisting_pids"])
                if (card["uuid"] != checkpoint["device_mapping"]["uuid"] or int(card["temperature.gpu"]) >= 80
                        or int(card["memory.free"]) < GPU_SPARE_MIB or new_processes):
                    raise RuntimeError(f"GPU no longer stable before {key}: {card}, unexpected PIDs {sorted(new_processes)}")
                checkpoint["gpu_samples"].append({"at": selected["at"], "selected": card,
                                                  "compute_processes": [row for row in selected["compute_processes"] if row["uuid"] == card["uuid"]],
                                                  "process_owners": selected["process_owners"]})
                sample_at = time.monotonic()
            try:
                record = simulate(runtime, context, worker, chain, manifest, index[key], digest, native[key[0], key[2]], recal)
            except (OSError, RuntimeError, KeyError, TypeError, ValueError, IndexError) as error:
                raise RuntimeError(f"failed phase {phase} at {key}: {index[key]['expected_path']}: {error}") from error
            checkpoint["cells"].append(record)
            checkpoint["gpu_budget_seconds"] = time.monotonic() - started
            write_json(checkpoint_path, checkpoint)
            print(phase, len(checkpoint["cells"]), len(planned), key, round(record["elapsed_seconds"], 2), flush=True)
        checkpoint["status"] = "all_cells_written"
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        error = sys.exc_info()[1]
        checkpoint["status"] = "gpu_ended_unverified" if error is None else "blocked"
        if error is not None:
            checkpoint["error"] = str(error)
        try:
            if worker is not None and hasattr(worker, "process"):
                try:
                    worker.close()
                except (BrokenPipeError, subprocess.TimeoutExpired):
                    if worker.process.poll() is None:
                        worker.process.terminate()
                        worker.process.wait(timeout=15)
                    worker.log.close()
                    raise
        finally:
            checkpoint["gpu_finished_at"] = now()
            checkpoint["gpu_budget_seconds"] = time.monotonic() - started
            write_json(checkpoint_path, checkpoint)
            checkpoint["gpu_after"] = snapshot(index_gpu)
            checkpoint["storage_after"] = storage(chain.parent, 0)
            write_json(checkpoint_path, checkpoint)
    if prior + checkpoint["gpu_budget_seconds"] > CAP_SECONDS or not checkpoint["storage_after"]["pass"]:
        raise RuntimeError(f"resource budget exceeded: {checkpoint_path}")
    after = inventory(chain, manifest, index, digest, digest=True)
    require_cells(paths.keys() | planned, after, index, exact=True)
    added = after.keys() - paths.keys()
    if added != planned or {tuple(row["cell"]) for row in checkpoint["cells"]} != added:
        raise ValueError(f"phase {phase} set difference does not match checkpoint: {checkpoint_path}")
    checkpoint["count_after"] = len(after)
    checkpoint["new_verified"] = len(added)
    checkpoint["added_hdf5_bytes"] = sum(row["bytes"] for row in checkpoint["cells"])
    checkpoint["status"] = "completed"
    write_json(checkpoint_path, checkpoint)
    if phase == "B":
        result = check_physical(chain, manifest, index, after, digest)
        write_json(stage2 / ("physical_B_recal.json" if recal else "physical_B.json"), result)
        print("B physical", result["status"], result["signed_displacement_median_cm"], result["seed_sensitive_pairs"], flush=True)
    return checkpoint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chain", type=Path, required=True)
    parser.add_argument("--phase", choices=("B", "C", "D", "E"), required=True)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--recal", action="store_true")
    args = parser.parse_args()
    chain = args.chain.resolve()
    with (chain / "stage2/gpu_phase.lock").open("ab") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        result = run_phase(chain, args.phase, args.gpu, args.recal)
    print(result["phase"], "verified", result["new_verified"], "new files; GPU budget seconds:", result["gpu_budget_seconds"])


if __name__ == "__main__":
    main()
