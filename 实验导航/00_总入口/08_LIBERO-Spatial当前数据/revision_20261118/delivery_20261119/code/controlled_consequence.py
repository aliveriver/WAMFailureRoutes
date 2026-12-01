"""Collection-only entry point. Imports and help never initialize a model or CUDA."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from controlled_common import (append, collection_source_selection, dump, extension_identities,
                               gpu_snapshot, identity,
                               load_context, now, read, reserve_job, resource_summary, sha, storage)


STAGES = ("restore-check", "collect-pilot", "collect-full")


def child_environment(context, gpu):
    root = context["root"]
    cache = root / "cache"
    env = dict(os.environ)
    env.update(PYTHONDONTWRITEBYTECODE="1", PYTHONNOUSERSITE="1", PYTHONHASHSEED="0",
               HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_XET="1",
               WANDB_MODE="offline", TOKENIZERS_PARALLELISM="false",
               CUDA_VISIBLE_DEVICES=gpu["index"], MUJOCO_EGL_DEVICE_ID=gpu["index"],
               MUJOCO_GL="egl", PYOPENGL_PLATFORM="egl", OMP_NUM_THREADS="4",
               OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", CUBLAS_WORKSPACE_CONFIG=":4096:8")
    for key, folder in {"UV_CACHE_DIR": "uv", "HF_HOME": "huggingface", "XDG_CACHE_HOME": "xdg",
                        "TORCH_HOME": "torch", "TORCH_EXTENSIONS_DIR": "torch_extensions",
                        "TRITON_CACHE_DIR": "triton", "NUMBA_CACHE_DIR": "numba",
                        "MPLCONFIGDIR": "matplotlib", "TMPDIR": "tmp", "TEMP": "tmp",
                        "TMP": "tmp"}.items():
        path = cache / folder
        path.mkdir(parents=True, exist_ok=True)
        env[key] = str(path)
    platform = Path(context["plan"]["paths"]["simulation_root"])
    config = root / "protocol/libero"
    config.mkdir(exist_ok=True)
    config_file = config / "config.yaml"
    if not config_file.exists():
        from controlled_common import atomic_bytes
        atomic_bytes(config_file, (platform / ".deployment/config/config.yaml").read_bytes())
    env["LIBERO_CONFIG_PATH"] = str(config)
    env["LIBEROPLUS_ROOT"] = str(platform)
    env["LD_LIBRARY_PATH"] = str(platform / ".deployment/sysroot/usr/lib/x86_64-linux-gnu") + ":" + env.get("LD_LIBRARY_PATH", "")
    env["MAGICK_HOME"] = str(platform / ".deployment/sysroot/usr")
    env["MAGICK_CONFIGURE_PATH"] = str(platform / ".deployment/sysroot/etc/ImageMagick-6") + ":" + str(platform / ".deployment/sysroot/usr/lib/x86_64-linux-gnu/ImageMagick-6.9.11/config-Q16")
    env["MAGICK_CODER_MODULE_PATH"] = str(platform / ".deployment/sysroot/usr/lib/x86_64-linux-gnu/ImageMagick-6.9.11/modules-Q16/coders")
    env["MAGICK_FILTER_MODULE_PATH"] = str(platform / ".deployment/sysroot/usr/lib/x86_64-linux-gnu/ImageMagick-6.9.11/modules-Q16/filters")
    env["PYTHONPATH"] = str(context["repository"]) + ":" + str(platform) + ":" + env.get("PYTHONPATH", "")
    return env


def validate_gate(context):
    root = context["root"]
    gate = read(root / "qa/pilot_gate.json")
    identities = extension_identities(context)
    if gate["identity"] != identities["pilot"]:
        raise ValueError("Pilot gate is not bound to the immutable pilot parent identity")
    if gate.get("status") not in ("pass", "fail"):
        raise ValueError("Pilot gate has no terminal status")
    for entry in gate["bound_evidence"]:
        if sha(entry["path"]) != entry["sha256"]:
            raise ValueError("Pilot gate bound evidence changed")
    metrics = read(root / "protocol/acceptance_metrics.json")
    if metrics["unresolved_operational_definitions"] or metrics["conflicts"]:
        raise ValueError("Pilot metric definitions require resolution")
    expected = {r["metric_id"] for r in metrics["metrics"]
                if r["stage"] == "pilot" and r["required_this_stage"]}
    results = gate["required_results"]
    if {r["metric_id"] for r in results} != expected:
        raise ValueError("Pilot gate lacks required metric results")
    allowed_extension_failures = {"pilot_mixed_pairs", "pilot_mixed_groups"}
    for result in results:
        if result["metric_id"] in allowed_extension_failures:
            if result["status"] not in ("pass", "fail") or result["value"] is None or result["n"] <= 0:
                raise ValueError("Pilot threshold result is incomplete")
            continue
        if result["status"] != "pass" or result["value"] is None or result["n"] <= 0 or not result["evidence"]:
            raise ValueError("Pilot gate contains fail/not_run/unknown or empty evidence")
    # Re-execute the independent raw-file recount. A hand-edited passed flag is insufficient.
    command = [sys.executable, "-B", str(context["repository"] / "controlled_independent.py"),
               "--root", str(root), "--episode-limit",
               str(context["plan"]["collection"]["episode_limit"]), "--verify-existing"]
    subprocess.run(command, check=True, env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "PYTHONDONTWRITEBYTECODE": "1"})
    recount = read(root / "qa/independent_recount.json")
    if recount["raw_manifest_sha256"] != gate["raw_manifest_sha256"] or recount["counts"]["candidates"] != 536:
        raise ValueError("Pilot independent raw manifest changed")


def launch(context, args):
    root = context["root"]
    if context["execution"].get("execution_authorized") is not True:
        raise ValueError("GPU launch is disabled until the revised execution record authorizes this stage")
    if args.stage not in context["execution"].get("authorized_stages", []):
        raise ValueError(f"Execution record does not authorize stage {args.stage}")
    if args.stage == "collect-pilot":
        small_sample = read(root / "qa/small_sample_gate.json")
        if small_sample.get("status") != "pass" or small_sample.get("formal_branch_count") != 8:
            raise ValueError("Passing eight-branch engineering gate is required before pilot collection")
    contracts = read(root / "qa/contracts.json")
    if contracts["status"] != "pass" or contracts["code"]["collection_sha256"] != context["code"]["collection_sha256"]:
        raise ValueError("Current code requires passing CPU contract evidence before GPU launch")
    if args.stage == "collect-full":
        validate_gate(context)
        if not read(root / "manifests/sources.json")["scaleup_source_count_qualified"]:
            raise ValueError("Independent source target insufficient")
    available, snapshot = gpu_snapshot(root, args.stage)
    if not available:
        append(root / "logs/resource_ledger.jsonl", {"job_id": snapshot["id"], "stage": args.stage,
               "status": "waiting_gpu", "queued_at": now(), "gpu_uuid": None,
               "gpu_snapshot": str(root / "logs" / ("gpu_" + snapshot["id"] + ".json"))})
        resource_summary(context)
        print(json.dumps({"status": "waiting_gpu", "stage": args.stage}))
        return 75
    gpu = available[0]
    # Before measured throughput exists, reserve a bounded probe. Subsequent starts
    # require a measured estimate and cannot silently consume an entire stage cap.
    timing_path = root / "qa/timing_probe.json"
    estimate = 1800
    if args.stage == "collect-pilot" and timing_path.exists():
        timing = read(timing_path)
        estimate = timing["estimated_remaining_pilot_seconds"]
    if args.stage == "restore-check" and timing_path.exists():
        timing = read(timing_path)
        if args.phase == "engineering":
            # The engineering gate runs eight complete branches and four
            # independent-process checks. The two-source probe estimate only
            # measures source-group setup time and is too small for this gate.
            estimate = max(1800, timing.get("restore_wall_seconds", 0) * 2)
        elif args.phase == "full":
            # Full restoration covers the remaining formal groups and resumes
            # from any references already committed in the restoration folder.
            # The engineering wall time is a per-source-group probe, not a
            # usable reservation for the full extension.
            estimate = max(timing.get("estimated_remaining_full_seconds", 0),
                           timing.get("estimated_all_source_restore_seconds", 0)) * 1.5
        else:
            groups = 16 if args.phase == "pilot" else 2
            estimate = timing["restore_wall_seconds"] / 2 * groups
    if args.stage == "collect-full":
        if not timing_path.exists():
            raise ValueError("Eight complete measured branches required before full collection")
        estimate = read(timing_path)["estimated_remaining_full_seconds"]
    job = reserve_job(context, args.stage, gpu, estimate)
    env = child_environment(context, gpu)
    env["CONTROLLED_JOB_ID"] = job["job_id"]
    env["CONTROLLED_JOB_DEADLINE"] = str(time.time() + estimate)
    env["CONTROLLED_JOB_BUDGET"] = job["budget"]
    paths = context["plan"]["paths"]
    command = [paths["uv"], "run", "--offline", "--no-project", "--python", paths["simulation_python"],
               "python", "-B", str(context["repository"] / "controlled_runtime.py"),
               args.stage, "--protocol", context["protocol_path"], "--execution", context["execution_path"],
               "--data-root", str(root), "--sources", str(root / "manifests/sources.json"), "--phase", args.phase]
    log_path = root / "logs" / (job["job_id"] + ".log")
    status = "failed"
    process = None
    try:
        with log_path.open("xb", buffering=0) as log:
            process = subprocess.Popen(command, cwd=context["repository"], env=env, stdout=log, stderr=subprocess.STDOUT)
            while process.poll() is None:
                append(root / "logs/resource_ledger.jsonl", {"job_id": job["job_id"], "status": "running",
                       "pid": process.pid, "heartbeat": now(), "command": command, "log": str(log_path)})
                time.sleep(10)
            status = "completed" if process.returncode == 0 else "failed"
        return process.returncode
    finally:
        # Child code stops at a branch boundary before its reservation deadline.
        # Never claim an unconfirmed interrupted job released its GPU reservation.
        if process is not None and process.poll() is not None:
            current = storage(root)["retained_bytes"]
            append(root / "logs/resource_ledger.jsonl", {"job_id": job["job_id"], "status": status,
                   "ended_at": now(), "heartbeat": now(), "exit_code": process.returncode,
                   "gpu_seconds": time.time() - job["start_epoch"],
                   "new_bytes": max(0, current - job["storage_before"]), "output_root": str(root)})
        resource_summary(context)


def source_dry_run(context):
    """Verify the bounded 60-group extension without touching raw or GPU."""
    root = context["root"]
    source_path = root / "manifests/sources.json"
    before = len(list((root / "raw").rglob("*.hdf5")))
    selected, selection = collection_source_selection(root, read(source_path), "collect-full")
    after = len(list((root / "raw").rglob("*.hdf5")))
    result = {
        "status": "pass" if selection["selected_groups"] == 60 and
        selection["duplicate_groups"] == 0 and selection["unassigned_groups"] == 0 and
        selection["pilot_groups_recollected"] == 0 and before == after else "fail",
        "stage": "collect-full-extension-dry-run",
        "selection": selection,
        "raw_hdf5_before": before,
        "raw_hdf5_after": after,
        "gpu_started": False,
        "source_manifest_sha256": sha(source_path),
        "code_identity": context["code"],
        "time": now(),
    }
    dump(root / "qa/full_source_selection_dry_run.json", result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if result["status"] != "pass":
        raise RuntimeError("Full source selection dry-run failed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("inventory", "validate-contract", "source-dry-run", "launch", "feature-audit", "audit", "export-preview", "recovery-audit", "resource-status"))
    parser.add_argument("stage", choices=STAGES, nargs="?")
    parser.add_argument("--protocol", required=True)
    parser.add_argument("--execution", required=True)
    parser.add_argument("--data-root")
    parser.add_argument("--sources")
    parser.add_argument("--phase", choices=("engineering", "pilot", "full"), default="pilot")
    args = parser.parse_args()
    context = load_context(args)
    if args.command == "inventory":
        from controlled_inventory import run
        run(context)
    elif args.command == "validate-contract":
        from controlled_contracts import run
        run(context)
    elif args.command == "source-dry-run":
        source_dry_run(context)
    elif args.command == "launch":
        if not args.stage:
            parser.error("launch requires a stage")
        return launch(context, args)
    elif args.command == "feature-audit":
        from controlled_features import run
        run(context, args.phase)
    elif args.command in ("audit", "recovery-audit"):
        from controlled_audit import audit, recovery
        (audit(context, args.phase) if args.command == "audit" else recovery(context))
    elif args.command == "export-preview":
        from controlled_preview import export
        export(context)
    else:
        print(json.dumps(resource_summary(context), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
