"""Resume only the uncompleted frozen D tuple set after a verified device change."""
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from common import frozen_inputs, read_json, sha, write_json
from egl_uuid import checked_egl_uuid
import gpu_preflight
import run_offsets
from validate_stage2_complete import inventory, manifest_rows, phase_sets, require_cells, verify_native

REPO = Path("/home/duankaidi/expierence/WAMFailureRoutes")
CAP_SECONDS = 25 * 3600


def descendants(pid):
    rows = subprocess.check_output(["ps", "-e", "-o", "pid=,ppid="], text=True)
    parent_of = {int(child): int(parent) for child, parent in map(str.split, rows.splitlines())}
    found = {pid}
    while True:
        expanded = found | {child for child, parent in parent_of.items() if parent in found}
        if expanded == found:
            return found
        found = expanded


def resume(chain: Path, gpu: int) -> None:
    stage2 = chain / "stage2"
    os.environ["STAGE2_ANALYSIS_SOURCES"] = str(stage2 / "analysis_sources")
    protocol, manifest, digest = frozen_inputs(chain)
    if gpu not in (0, 2):
        raise ValueError(f"only the user-approved GPU 0 or 2 may be used: {gpu}")
    for name, expected in protocol["runtime_sha256"].items():
        path = REPO / name
        if sha(path) != expected:
            raise ValueError(f"simulation runtime changed: {path}")

    index = manifest_rows(chain, manifest)
    phases = phase_sets(manifest, index)
    paths = inventory(chain, manifest, index, digest, digest=True)
    checkpoints = stage2 / "checkpoints"
    checkpoint_path = checkpoints / "D.json"
    checkpoint = read_json(checkpoint_path)
    if checkpoint["status"] != "blocked" or checkpoint["protocol_sha256"] != digest:
        raise ValueError(f"D resume requires the blocked checkpoint under the frozen protocol: {checkpoint_path}")
    for phase in ("B", "C"):
        prior = read_json(checkpoints / f"{phase}.json")
        if prior["status"] != "completed" or prior["protocol_sha256"] != digest:
            raise ValueError(f"D resume requires completed {phase}: {checkpoints / f'{phase}.json'}")

    planned = phases["D"]
    recorded = {tuple(row["cell"]): row for row in checkpoint["cells"]}
    if len(recorded) != len(checkpoint["cells"]) or not recorded.keys() <= planned:
        raise ValueError(f"blocked D checkpoint has duplicate or out-of-phase tuples: {checkpoint_path}")
    existing = paths.keys() & planned
    if existing != recorded.keys():
        raise ValueError(f"D file/checkpoint set differs: files-only={sorted(existing - recorded.keys())}; checkpoint-only={sorted(recorded.keys() - existing)}")
    for key, row in recorded.items():
        side = read_json(paths[key].with_suffix(".json"))
        if (row["file"], row["bytes"], row["sha256"]) != (
                index[key]["expected_path"], side["bytes"], side["data_sha256"]):
            raise ValueError(f"D checkpoint evidence mismatch {key}: {paths[key]}")
    remaining = planned - existing
    if not remaining:
        raise ValueError("D has no missing tuples; run the formal validator instead of relaunching")
    require_cells(phases["B"] | phases["C"] | existing, paths, index, exact=True)

    previous_checkpoints = [read_json(path) for path in sorted(checkpoints.glob("*.json"))]
    budget_before = protocol["historical_gpu_allowance_seconds"] + sum(
        row["gpu_budget_seconds"] for row in previous_checkpoints)
    available = CAP_SECONDS - budget_before
    estimate = sum(20.0 for _ in remaining)
    if available < estimate + 180:
        raise ValueError(f"remaining D tuple set does not fit the GPU budget: {len(remaining)} units, estimate {estimate:.1f}s, available {available:.1f}s")

    capacity = run_offsets.storage(chain.parent, run_offsets.CELL_PEAK_BYTES * len(remaining))
    if not capacity["pass"]:
        raise RuntimeError(f"remaining D batch exceeds the storage envelope: {capacity}")
    native = {(state, repetition): verify_native(chain, index[state, 0, repetition])
              for state, repetition in sorted({(key[0], key[2]) for key in remaining})}

    os.environ.update(CUDA_VISIBLE_DEVICES=str(gpu), MUJOCO_EGL_DEVICE_ID=str(gpu),
                      CUDA_DEVICE_ORDER="PCI_BUS_ID", MUJOCO_GL="egl")
    gpu_preflight.checked_egl = checked_egl_uuid
    preflight = gpu_preflight.snapshot(gpu)
    preflight_attempt = len(checkpoint.get("gpu_attempts", [])) + (1 if checkpoint.get("gpu_attempts") else 2)
    preflight_path = stage2 / f"resource_preflight_D_resume_{preflight_attempt}.json"
    write_json(preflight_path, preflight)
    mapping = gpu_preflight.device_mapping(gpu, preflight, run_offsets.GPU_PEAK_MIB,
                                           run_offsets.GPU_SPARE_MIB)
    if mapping["uuid"] != preflight["selected"]["uuid"]:
        raise ValueError(f"preflight UUID changed during mapping: {mapping}, {preflight['selected']}")

    attempts = checkpoint.setdefault("gpu_attempts", [])
    if not attempts:
        if not all(key in checkpoint for key in ("gpu_preflight", "gpu_after", "device_mapping")):
            raise ValueError(f"blocked D checkpoint lacks first-attempt resource evidence: {checkpoint_path}")
        attempts.append({"name": "D_initial_blocked", "status": "blocked",
                         "started_at": checkpoint["started_at"],
                         "gpu_finished_at": checkpoint["gpu_finished_at"],
                         "gpu_budget_seconds": checkpoint["gpu_budget_seconds"],
                         "device_mapping": checkpoint["device_mapping"],
                         "gpu_preflight": checkpoint["gpu_preflight"],
                         "gpu_after": checkpoint["gpu_after"], "error": checkpoint["error"]})
    elif sum(row["gpu_budget_seconds"] for row in attempts) != checkpoint["gpu_budget_seconds"]:
        raise ValueError(f"D attempt ledger and budget disagree before resume: {checkpoint_path}")

    state_order = {state: number for number, state in enumerate(sum(manifest["layers"].values(), []))}
    ordered = sorted(remaining, key=lambda key: (state_order[key[0]], key[2], key[1]))
    run_number = len(attempts) + 1
    work = stage2 / "worker" / f"D_resume_{run_number}"
    work.mkdir(parents=True, exist_ok=False)
    for name in ("logs", "qa", "tmp"):
        (work / name).mkdir()
    sys.path[:0] = [str(REPO), str(chain / "stage1")]
    import controlled_runtime as runtime
    import stage1_context

    context = {**stage1_context.build_context(), "root": work}
    os.environ["CONTROLLED_JOB_ID"] = f"headroom_stage2_v2_D_resume_{run_number}"
    attempt_start = time.monotonic()
    attempt = {"name": f"D_resume_{run_number}", "status": "starting", "started_at": run_offsets.now(),
               "new_expected": len(remaining), "cells": [], "gpu_budget_seconds": 0.,
               "device_mapping": mapping, "gpu_preflight": preflight, "storage_before": capacity,
               "preflight_file": str(preflight_path),
               "budget_used_before_seconds": budget_before, "gpu_limit_seconds": CAP_SECONDS,
               "gpu_samples": []}
    attempts.append(attempt)
    checkpoint["status"] = "resuming"
    checkpoint["error"] = checkpoint.get("error")
    write_json(checkpoint_path, checkpoint)

    def deadline(_signal, _frame):
        raise TimeoutError("Stage 2 GPU budget exhausted before the next atomic cell commit")

    signal.signal(signal.SIGALRM, deadline)
    signal.setitimer(signal.ITIMER_REAL, available - 120)
    worker = None
    error = None
    try:
        attempt["status"] = "running"
        worker = runtime.Policy.__new__(runtime.Policy)
        runtime.Policy.__init__(worker, context)
        sample_at = 0.
        for key in ordered:
            if time.monotonic() - sample_at >= 60:
                selected = gpu_preflight.snapshot(gpu)
                card = selected["selected"]
                own = {os.getpid(), worker.process.pid}
                descendants_now = descendants(os.getpid()) | descendants(worker.process.pid)
                new_processes = set(selected["preexisting_pids"]) - descendants_now - set(preflight["preexisting_pids"])
                if (card["uuid"] != mapping["uuid"] or int(card["temperature.gpu"]) >= 80
                        or int(card["memory.free"]) < run_offsets.GPU_SPARE_MIB or new_processes
                        or any(not owner for owner in selected["process_owners"])):
                    raise RuntimeError(f"GPU no longer stable before {key}: {card}, unexpected PIDs {sorted(new_processes)}")
                attempt["gpu_samples"].append({"at": selected["at"], "selected": card,
                    "compute_processes": [row for row in selected["compute_processes"] if row["uuid"] == card["uuid"]],
                    "process_owners": selected["process_owners"]})
                sample_at = time.monotonic()

            try:
                record = run_offsets.simulate(runtime, context, worker, chain, manifest, index[key], digest,
                                              native[key[0], key[2]], False)
            except (OSError, RuntimeError, KeyError, TypeError, ValueError, IndexError) as exc:
                raise RuntimeError(f"failed resumed D cell {key}: {index[key]['expected_path']}: {exc}") from exc
            attempt["cells"].append(record)
            checkpoint["cells"].append(record)
            attempt["gpu_budget_seconds"] = time.monotonic() - attempt_start
            checkpoint["gpu_budget_seconds"] = sum(row["gpu_budget_seconds"] for row in attempts)
            write_json(checkpoint_path, checkpoint)
            print("D-resume", len(attempt["cells"]), len(remaining), key,
                  round(record["elapsed_seconds"], 2), flush=True)
        attempt["status"] = "all_cells_written"
    except BaseException as exc:
        error = exc
        attempt["status"] = "blocked"
        attempt["error"] = str(exc)
        raise
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        try:
            if worker is not None and hasattr(worker, "process"):
                worker.close()
        finally:
            attempt["gpu_finished_at"] = run_offsets.now()
            attempt["gpu_budget_seconds"] = time.monotonic() - attempt_start
            attempt["gpu_after"] = gpu_preflight.snapshot(gpu)
            attempt["storage_after"] = run_offsets.storage(chain.parent, 0)
            checkpoint["gpu_budget_seconds"] = sum(row["gpu_budget_seconds"] for row in attempts)
            checkpoint["gpu_finished_at"] = attempt["gpu_finished_at"]
            checkpoint["gpu_after"] = attempt["gpu_after"]
            write_json(checkpoint_path, checkpoint)
        if error is not None:
            checkpoint["status"] = "blocked"
            checkpoint["error"] = f"{error}"
            write_json(checkpoint_path, checkpoint)

    final_paths = inventory(chain, manifest, index, digest, digest=True)
    require_cells(phases["B"] | phases["C"] | planned, final_paths, index, exact=True)
    added = final_paths.keys() - (paths.keys() - existing)
    if added != planned or {tuple(row["cell"]) for row in checkpoint["cells"]} != planned:
        raise ValueError(f"resumed D set difference/checkpoint mismatch: files={len(added)} checkpoint={len(checkpoint['cells'])} expected={len(planned)}")
    checkpoint["count_after"] = len(final_paths)
    checkpoint["new_verified"] = len(planned)
    checkpoint["status"] = "completed"
    checkpoint["resume_device_uuid"] = mapping["uuid"]
    checkpoint["resume_added"] = len(remaining)
    write_json(checkpoint_path, checkpoint)
    print("D completed", len(planned), "unique cells; resume device", mapping["uuid"], flush=True)


def main() -> None:
    if len(sys.argv) != 3:
        raise SystemExit("usage: resume_stage2_D.py CHAIN GPU_INDEX")
    chain, gpu = Path(sys.argv[1]).resolve(), int(sys.argv[2])
    lock_path = chain / "stage2/gpu_phase.lock"
    with lock_path.open("ab") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        resume(chain, gpu)


if __name__ == "__main__":
    main()
