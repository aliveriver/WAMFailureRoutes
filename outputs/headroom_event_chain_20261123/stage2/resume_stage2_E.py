"""Select a verified GPU and resume the exact remaining Stage E tuples."""
import fcntl
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

import numpy as np

from common import frozen_inputs, read_json, sha, write_json
from egl_uuid import checked_egl_uuid
import gpu_preflight
import run_offsets
from validate_stage2_complete import inventory, manifest_rows, phase_sets, require_cells, verify_native

REPO = Path("/home/duankaidi/expierence/WAMFailureRoutes")
CAP_SECONDS = 25 * 3600
STORAGE_TIMEOUT_SECONDS = 600


def check_storage(project, added_bytes, frozen):
    used = int(subprocess.check_output(["du", "-sB1", str(project)], text=True,
                                       timeout=STORAGE_TIMEOUT_SECONDS).split()[0])
    free = shutil.disk_usage(project).free
    cap, reserve = frozen["cap_bytes"], frozen["required_free_bytes"]
    return {"project": str(project), "project_bytes": used, "free_bytes": free,
            "projected_batch_bytes": added_bytes, "cap_bytes": cap, "required_free_bytes": reserve,
            "pass": used + added_bytes <= cap and free - added_bytes >= reserve}


def descendants(roots):
    rows = subprocess.check_output(["ps", "-e", "-o", "pid=,ppid="], text=True)
    parent_of = {int(child): int(parent) for child, parent in map(str.split, rows.splitlines())}
    found = set(roots)
    while True:
        expanded = found | {child for child, parent in parent_of.items() if parent in found}
        if expanded == found:
            return found
        found = expanded


def discover_gpu(peak_mib: int, reserve_mib: int) -> tuple[int | None, dict]:
    indices = [int(line.strip()) for line in gpu_preflight.smi(
        "--query-gpu=index", "--format=csv,noheader,nounits").splitlines()]
    if not indices or len(indices) != len(set(indices)):
        raise RuntimeError(f"invalid GPU indices from nvidia-smi: {indices}")
    snapshots = {index: gpu_preflight.snapshot(index) for index in indices}
    candidates = []
    rejected = {}
    for index, evidence in snapshots.items():
        card = evidence["selected"]
        try:
            gpu_preflight.require_headroom(evidence, peak_mib, reserve_mib)
        except RuntimeError as error:
            rejected[index] = str(error)
            continue
        if not evidence["preexisting_pids"] and int(card["utilization.gpu"]) != 0:
            rejected[index] = "GPU utilization with unverified process ownership"
            continue
        candidates.append((bool(evidence["preexisting_pids"]), -int(card["memory.free"]), index))
    confirmed = {}
    selected = None
    if candidates:
        time.sleep(5)
    for _, _, index in sorted(candidates):
        before = snapshots[index]
        after = gpu_preflight.snapshot(index)
        confirmed[index] = after
        try:
            gpu_preflight.require_headroom(after, peak_mib, reserve_mib)
        except RuntimeError as error:
            rejected[index] = str(error)
            continue
        old, new = before["selected"], after["selected"]
        if ((old["uuid"], old["pci.bus_id"]) != (new["uuid"], new["pci.bus_id"])
                or before["preexisting_pids"] != after["preexisting_pids"]
                or before["process_owners"] != after["process_owners"]
                or abs(int(old["memory.used"]) - int(new["memory.used"])) > 512
                or (not after["preexisting_pids"] and int(new["utilization.gpu"]) != 0)):
            rejected[index] = "GPU identity, occupants, utilization or VRAM changed during preflight"
            continue
        selected = index
        break
    return selected, {
        "cards": snapshots,
        "confirmation_snapshots": confirmed,
        "rejected": rejected,
        "selected_index": selected,
        "peak_mib": peak_mib,
        "reserve_mib": reserve_mib,
    }


def resume(chain: Path) -> None:
    stage2 = chain / "stage2"
    if sha(stage2 / "protocol.json") != "cdeec089288c5c151379b51e2043d50a34bff3b98add4550e5765c9ae0a28e02":
        raise ValueError(f"unexpected frozen Stage 2 protocol: {stage2 / 'protocol.json'}")
    os.environ["STAGE2_ANALYSIS_SOURCES"] = str(stage2 / "analysis_sources")
    protocol, manifest, digest = frozen_inputs(chain)
    for name, expected in protocol["runtime_sha256"].items():
        runtime_file = REPO / name
        if sha(runtime_file) != expected:
            raise ValueError(f"frozen simulation runtime changed: {runtime_file}")

    index = manifest_rows(chain, manifest)
    phases = phase_sets(manifest, index)
    paths = inventory(chain, manifest, index, digest, digest=True)
    checkpoints = stage2 / "checkpoints"
    first_attempt_path = checkpoints / "E.json"
    first_attempt = read_json(first_attempt_path)
    if (first_attempt["phase"] != "E" or first_attempt["protocol_sha256"] != digest
            or first_attempt["status"] != "blocked" or first_attempt.get("cells")
            or first_attempt["new_expected"] != len(phases["E"])
            or not first_attempt["error"]):
        raise ValueError(f"first E checkpoint is not an auditable zero-cell preflight failure: {first_attempt_path}")
    retry_paths = sorted((path for path in checkpoints.glob("E_retry*.json")),
                         key=lambda path: 1 if path.stem == "E_retry" else int(path.stem.rsplit("_", 1)[1]))
    expected_retry_names = ["E_retry.json"] + [f"E_retry_{number}.json" for number in range(2, len(retry_paths) + 1)]
    if [path.name for path in retry_paths] != expected_retry_names[:len(retry_paths)]:
        raise ValueError(f"Stage E retry checkpoint sequence is not contiguous: {retry_paths}")
    retry_path = checkpoints / ("E_retry.json" if not retry_paths else f"E_retry_{len(retry_paths) + 1}.json")

    for phase in ("B", "C", "D"):
        checkpoint_path = checkpoints / f"{phase}.json"
        checkpoint = read_json(checkpoint_path)
        if checkpoint["status"] != "completed" or checkpoint["protocol_sha256"] != digest:
            raise ValueError(f"E retry requires a completed {phase} checkpoint: {checkpoint_path}")
        recorded = {tuple(row["cell"]): row for row in checkpoint["cells"]}
        if len(recorded) != len(checkpoint["cells"]) or recorded.keys() != phases[phase]:
            raise ValueError(f"{phase} checkpoint tuples differ from frozen set: {checkpoint_path}")
        for key, row in recorded.items():
            side = read_json(paths[key].with_suffix(".json"))
            if (row["file"], row["bytes"], row["sha256"]) != (
                    index[key]["expected_path"], side["bytes"], side["data_sha256"]):
                raise ValueError(f"{phase} checkpoint evidence mismatch {key}: {paths[key]}")

    screen = read_json(stage2 / "screening.json")
    gate = read_json(stage2 / "gate.json")
    complete = read_json(stage2 / "complete_grid.json")
    decision = read_json(stage2 / "E_decision.json")
    if (screen["status"] != "screening_pass" or screen["S1"] or screen["S2"]
            or gate["final"] is not True or gate["G1_prime"]["pass"] is not True
            or gate["design"]["protocol_sha256"] != digest
            or complete["final"] is not True or complete["coverage"] != "M 30/30"
            or complete["offsets_found"] != 1440 or decision["decision"] != "run"
            or decision["prerequisites"] != {"D_completed": True, "M_complete": True,
                                               "G1_prime_pass": True, "protocol_match": True}
            or decision["G1_prime"] != gate["G1_prime"]
            or decision["expected_offset_cells"] != 1920
            or decision["measured_D_cells"] != 1248
            or decision["gpu_cap_seconds"] != CAP_SECONDS
            or decision["gpu_projection_pass"] is not True
            or decision["storage_pass"] is not True):
        raise ValueError(f"E retry no longer passes its frozen decision and M-layer gates: {stage2}")

    planned = phases["E"]
    prior_e_cells = {}
    prior_retry_seconds = 0.0
    for prior_path in retry_paths:
        prior = read_json(prior_path)
        expected_name = prior_path.stem
        if (prior["phase"] != "E" or prior["name"] != expected_name
                or prior["protocol_sha256"] != digest
                or prior["new_expected"] != len(planned) - len(prior_e_cells)
                or prior["status"] != "blocked"):
            raise ValueError(f"prior E retry is not a closed blocked attempt: {prior_path}")
        prior_retry_seconds += prior["gpu_budget_seconds"]
        for record in prior["cells"]:
            key = tuple(record["cell"])
            if key not in planned or key in prior_e_cells:
                raise ValueError(f"duplicate or out-of-plan Stage E retry tuple {key}: {prior_path}")
            side = read_json(paths[key].with_suffix(".json"))
            if (record["file"], record["bytes"], record["sha256"]) != (
                    index[key]["expected_path"], side["bytes"], side["data_sha256"]):
                raise ValueError(f"prior E retry tuple evidence mismatch {key}: {paths[key]}")
            prior_e_cells[key] = record
    existing = paths.keys() & planned
    if existing != prior_e_cells.keys():
        raise ValueError(f"E tuple/file set differs from the failed checkpoint: files={sorted(existing - prior_e_cells.keys())}; "
                         f"checkpoint={sorted(prior_e_cells.keys() - existing)}")
    remaining = planned - existing
    expected_remaining = len(planned) - len(prior_e_cells)
    if not remaining or len(remaining) != expected_remaining:
        raise ValueError(f"E retry expected exact remainder {expected_remaining}; found {len(remaining)}")
    require_cells(set().union(phases["B"], phases["C"], phases["D"], existing), paths, index, exact=True)

    checkpoint_files = sorted(path for path in checkpoints.glob("*.json")
                              if path.name != "E.json" and not path.name.startswith("E_retry"))
    checkpoint_rows = [read_json(path) for path in checkpoint_files]
    checkpoint_seconds = sum(row["gpu_budget_seconds"] for row in checkpoint_rows)
    for row in checkpoint_rows:
        attempts = row.get("gpu_attempts", [])
        if attempts and abs(sum(item["gpu_budget_seconds"] for item in attempts) - row["gpu_budget_seconds"]) > 1e-6:
            raise ValueError(f"GPU attempt ledger disagrees with checkpoint {row['phase']}")
    history_paths = sorted((stage2 / "history_environment_blocked_20261126/checkpoints").glob("C_attempt*.json"))
    history_rows = [read_json(path) for path in history_paths]
    history_seconds = sum(row["gpu_budget_seconds"] for row in history_rows)
    pre_e_ledger = protocol["historical_gpu_allowance_seconds"] + checkpoint_seconds + history_seconds
    if abs(pre_e_ledger + first_attempt["gpu_budget_seconds"] - decision["accounted_gpu_seconds_before_E"]) > 1e-6:
        raise ValueError(f"E GPU budget decision no longer matches the pre-E attempt ledger: {pre_e_ledger + first_attempt['gpu_budget_seconds']}")
    accounted = decision["accounted_gpu_seconds_before_E"] + prior_retry_seconds
    available = CAP_SECONDS - accounted

    measured = [row["elapsed_seconds"] / row["steps"] for row in read_json(checkpoints / "D.json")["cells"]]
    seconds_per_step = float(np.percentile(measured, 90))
    projected = 180.0 + seconds_per_step * sum(220 - index[key]["decision_step"] for key in remaining)
    if projected + 120.0 > available or not decision["storage_pass"]:
        raise ValueError(f"E retry exceeds frozen GPU/storage headroom: projected={projected + 120:.1f}s available={available:.1f}s")
    frozen_storage = decision["storage_projection"]
    try:
        capacity = check_storage(chain.parent, run_offsets.CELL_PEAK_BYTES * len(remaining), frozen_storage)
    except subprocess.TimeoutExpired as exc:
        wait_path = stage2 / f"resource_wait_storage_{retry_path.stem}_{time.time_ns()}.json"
        write_json(wait_path, {"status": "blocked_storage_preflight_timeout", "at": run_offsets.now(),
                               "protocol_sha256": digest, "remaining_cells": len(remaining),
                               "gpu_budget_seconds": 0.0, "error": str(exc)})
        raise
    if (not capacity["pass"] or frozen_storage["pass"] is not True
            or capacity["project"] != frozen_storage["project"]
            or capacity["projected_batch_bytes"] > frozen_storage["projected_batch_bytes"]
            or capacity["cap_bytes"] != frozen_storage["cap_bytes"]
            or capacity["required_free_bytes"] != frozen_storage["required_free_bytes"]):
        raise ValueError(f"E retry storage gate no longer passes the frozen envelope: current={capacity}; frozen={frozen_storage}")
    native = {(state, rep): verify_native(chain, index[state, 0, rep])
              for state, rep in sorted({(key[0], key[2]) for key in remaining})}

    gpu, gpu_scan = discover_gpu(run_offsets.GPU_PEAK_MIB, run_offsets.GPU_SPARE_MIB)
    if gpu is None:
        wait_path = stage2 / f"resource_wait_{retry_path.stem}_{time.time_ns()}.json"
        write_json(wait_path, {"status": "blocked_no_safe_gpu", "protocol_sha256": digest,
                               "remaining_cells": len(remaining), "gpu_scan": gpu_scan})
        raise RuntimeError(f"nvidia-smi found no stable GPU with safe headroom: {wait_path}")
    os.environ.update(CUDA_VISIBLE_DEVICES=str(gpu), MUJOCO_EGL_DEVICE_ID=str(gpu),
                      CUDA_DEVICE_ORDER="PCI_BUS_ID", MUJOCO_GL="egl")
    gpu_preflight.checked_egl = checked_egl_uuid
    preflight = gpu_scan["confirmation_snapshots"][gpu]
    scan_path = stage2 / f"resource_scan_{retry_path.stem}.json"
    write_json(scan_path, gpu_scan)
    preflight_path = stage2 / f"resource_preflight_{retry_path.stem}.json"
    write_json(preflight_path, preflight)
    attempt = {"phase": "E", "name": retry_path.stem, "status": "starting", "protocol_sha256": digest,
               "source_failed_checkpoint": "checkpoints/E.json", "source_failed_checkpoint_sha256": sha(first_attempt_path),
               "source_prior_retries": [path.relative_to(stage2).as_posix() for path in retry_paths],
               "count_before": len(paths), "new_expected": len(remaining), "cells": [],
               "started_at": run_offsets.now(), "storage_before": capacity,
               "gpu_scan_file": str(scan_path), "gpu_scan": gpu_scan,
               "gpu_preflight": preflight, "device_mapping": None, "preflight_file": str(preflight_path),
               "budget_used_before_seconds": accounted, "projected_gpu_seconds": projected,
               "gpu_limit_seconds": CAP_SECONDS, "gpu_budget_seconds": 0.0, "gpu_samples": []}
    write_json(retry_path, attempt)
    started = time.monotonic()
    try:
        mapping = gpu_preflight.device_mapping(gpu, preflight, run_offsets.GPU_PEAK_MIB,
                                               run_offsets.GPU_SPARE_MIB)
        if (mapping["uuid"], mapping["cuda"]["pci"]) != (
                preflight["selected"]["uuid"], gpu_preflight.pci(preflight["selected"]["pci.bus_id"])):
            raise ValueError(f"GPU UUID or PCI changed during E retry preflight: {mapping}")
    except BaseException as exc:
        attempt["status"] = "blocked"
        attempt["error"] = str(exc)
        attempt["gpu_budget_seconds"] = time.monotonic() - started
        attempt["gpu_finished_at"] = run_offsets.now()
        attempt["gpu_after"] = gpu_preflight.snapshot(gpu)
        write_json(retry_path, attempt)
        raise
    print(retry_path.stem, len(remaining), "remaining cells; GPU", gpu, mapping["uuid"],
          "shared", mapping["shared"], "usable seconds", round(available, 1), flush=True)

    state_order = {state: number for number, state in enumerate(sum(manifest["layers"].values(), []))}
    ordered = sorted(remaining, key=lambda key: (state_order[key[0]], key[2], key[1]))
    work = stage2 / f"worker/{retry_path.stem}"
    work.mkdir(parents=True, exist_ok=False)
    for name in ("logs", "qa", "tmp"):
        (work / name).mkdir()
    sys.path[:0] = [str(REPO), str(chain / "stage1")]
    os.environ["CONTROLLED_JOB_ID"] = f"headroom_stage2_v2_{retry_path.stem}"
    import controlled_runtime as runtime
    import stage1_context

    context = {**stage1_context.build_context(), "root": work}
    attempt["device_mapping"] = mapping
    write_json(retry_path, attempt)

    def deadline(_signal, _frame):
        raise TimeoutError("Stage E GPU budget exhausted before the next atomic cell commit")

    signal.signal(signal.SIGALRM, deadline)
    signal.setitimer(signal.ITIMER_REAL, available - 120.0 - (time.monotonic() - started))
    worker = None
    error = None
    try:
        attempt["status"] = "running"
        worker = runtime.Policy.__new__(runtime.Policy)
        runtime.Policy.__init__(worker, context)
        sample_at = 0.0
        for key in ordered:
            if time.monotonic() - sample_at >= 60:
                sample = gpu_preflight.snapshot(gpu)
                card = sample["selected"]
                managed = descendants({os.getpid(), worker.process.pid})
                new_pids = set(sample["preexisting_pids"]) - managed - set(preflight["preexisting_pids"])
                if (card["uuid"] != mapping["uuid"] or int(card["temperature.gpu"]) >= 80
                        or int(card["memory.free"]) < run_offsets.GPU_SPARE_MIB or new_pids
                        or any(not owner for owner in sample["process_owners"])):
                    raise RuntimeError(f"GPU changed or lost headroom before E cell {key}: {card}, unexpected PIDs={sorted(new_pids)}")
                attempt["gpu_samples"].append({"at": sample["at"], "selected": card,
                    "compute_processes": [row for row in sample["compute_processes"] if row["uuid"] == card["uuid"]],
                    "process_owners": sample["process_owners"]})
                sample_at = time.monotonic()
            try:
                record = run_offsets.simulate(runtime, context, worker, chain, manifest, index[key], digest,
                                              native[key[0], key[2]], False)
            except (OSError, RuntimeError, KeyError, TypeError, ValueError, IndexError) as exc:
                raise RuntimeError(f"failed {retry_path.stem} cell {key}: {index[key]['expected_path']}: {exc}") from exc
            attempt["cells"].append(record)
            attempt["gpu_budget_seconds"] = time.monotonic() - started
            write_json(retry_path, attempt)
            print(retry_path.stem, len(attempt["cells"]), len(ordered), key,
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
            attempt["gpu_budget_seconds"] = time.monotonic() - started
            attempt["gpu_after"] = gpu_preflight.snapshot(gpu)
            write_json(retry_path, attempt)
            try:
                attempt["storage_after"] = check_storage(chain.parent, 0, frozen_storage)
            except subprocess.TimeoutExpired as exc:
                attempt["storage_verification_error"] = str(exc)
                write_json(retry_path, attempt)
                raise
            write_json(retry_path, attempt)

    if accounted + attempt["gpu_budget_seconds"] > CAP_SECONDS or not attempt["storage_after"]["pass"]:
        raise RuntimeError(f"Stage E resource gate failed after run: {retry_path}")
    after = inventory(chain, manifest, index, digest, digest=True)
    require_cells(paths.keys() | remaining, after, index, exact=True)
    added = after.keys() - paths.keys()
    if added != remaining or {tuple(row["cell"]) for row in attempt["cells"]} != added:
        raise ValueError(f"Stage E set difference/checkpoint mismatch: files={len(added)} checkpoint={len(attempt['cells'])}")
    attempt["count_after"] = len(after)
    attempt["new_verified"] = len(added)
    attempt["added_hdf5_bytes"] = sum(row["bytes"] for row in attempt["cells"])
    attempt["status"] = "completed"
    write_json(retry_path, attempt)
    print("E completed", len(added), "unique cells", mapping["uuid"], flush=True)


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit("usage: resume_stage2_E.py CHAIN (auto-selects a verified GPU)")
    chain = Path(sys.argv[1]).resolve()
    lock = chain / "stage2/gpu_phase.lock"
    with lock.open("ab") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        resume(chain)


if __name__ == "__main__":
    main()
