"""Opaque project-only migration. Never open dataset samples or labels."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

ROOT = Path("/home/Data3/duankaidi/WAMFailureRoutes/frozen_consequence_20261109")
SOURCES = (
    (Path("/home/Data2/duankaidi/WAMFailureRoutes"), Path("/home/Data3/duankaidi/WAMFailureRoutes")),
    (Path("/home/Data2/duankaidi/CureWM"), Path("/home/Data3/duankaidi/WAMFailureRoutes/legacy_curewm")),
)


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 2**20), b""):
            h.update(block)
    return h.hexdigest()


def dump(name, value):
    ROOT.mkdir(parents=True, exist_ok=True)
    temp = ROOT / (name + ".tmp")
    temp.write_text(json.dumps(value, indent=2) + "\n")
    temp.replace(ROOT / name)


def inventory():
    rows = []
    for source, target in SOURCES:
        assert source.resolve() == source and source.stat().st_uid == os.getuid()
        for base, dirs, files in os.walk(source, followlinks=False):
            for name in files + [d for d in dirs if (Path(base) / d).is_symlink()]:
                p = Path(base) / name
                if p.lstat().st_uid != os.getuid():
                    raise RuntimeError(f"Unowned asset: {p}")
                rows.append({
                    "source": str(p), "target": str(target / p.relative_to(source)),
                    "bytes": p.lstat().st_size, "symlink": os.readlink(p) if p.is_symlink() else None,
                    "owner": "duankaidi",
                    "decision": "retain_and_migrate_opaque",
                    "purpose": "historical_data_weights_cache_results_or_provenance",
                    "reference": "legacy_manifests_and_code_absolute_paths_preserved",
                })
    return rows


def migrate():
    rows = inventory()
    dump("migration_inventory.json", {
        "created": time.time(), "files": rows,
        "source_bytes": sum(r["bytes"] for r in rows if r["symlink"] is None),
        "free_before": {str(p): shutil.disk_usage(p).free for p in (Path("/home/Data2"), Path("/home/Data3"))},
        "data1": "not_accessed", "cleanup": "forbidden_until_scorer_reproduction_passes",
    })
    total = 0
    with (ROOT / "migration_verified.jsonl").open("w", buffering=1) as log:
        for i, row in enumerate(rows):
            source, target = Path(row["source"]), Path(row["target"])
            target.parent.mkdir(parents=True, exist_ok=True)
            if row["symlink"] is not None:
                if target.is_symlink():
                    if os.readlink(target) != row["symlink"]:
                        raise RuntimeError(f"Symlink conflict: {target}")
                elif target.exists():
                    raise RuntimeError(f"Type conflict: {target}")
                else:
                    target.symlink_to(row["symlink"])
                record = {**row, "verified": True}
            else:
                digest = sha(source)
                if target.exists() and (target.stat().st_size != row["bytes"] or sha(target) != digest):
                    target = target.with_name(target.name + ".from_data2")
                    if target.exists() and sha(target) != digest:
                        target = target.with_name(target.name + "." + digest[:10])
                if not target.exists():
                    temporary = target.with_name(target.name + ".migration_partial")
                    shutil.copy2(source, temporary)
                    temporary.replace(target)
                if target.stat().st_size != row["bytes"] or sha(target) != digest or sha(source) != digest:
                    raise RuntimeError(f"Copy mismatch or source mutation: {source}")
                record = {**row, "target": str(target), "sha256": digest, "verified": True}
                total += row["bytes"]
            log.write(json.dumps(record) + "\n")
            if i % 100 == 0:
                print(json.dumps({"verified": i + 1, "files": len(rows), "bytes": total}), flush=True)
    dump("migration_status.json", {
        "status": "copy_verified_pending_path_switch_and_gpu_reproduction",
        "files": len(rows), "verified_bytes": total, "data1": "not_accessed",
        "deleted_bytes": 0, "conflicts_preserved": True,
        "manifest_sha256": sha(ROOT / "migration_verified.jsonl"),
        "source_cleanup_authorized_only_after": "same_environment_D_195_reproduction",
    })


def activate():
    status = json.loads((ROOT / "migration_status.json").read_text())
    if status["status"] != "copy_verified_pending_path_switch_and_gpu_reproduction":
        raise RuntimeError("Copy verification is incomplete")
    verified = [json.loads(line) for line in (ROOT / "migration_verified.jsonl").read_text().splitlines()]
    conflicts = [r for r in verified if r["target"] != next(
        str(target / Path(r["source"]).relative_to(source))
        for source, target in SOURCES if Path(r["source"]).is_relative_to(source))]
    if conflicts:
        raise RuntimeError("Resolve preserved filename conflicts before switching paths")
    links = {}
    legacy = Path("/home/duankaidi/expierence/CureWM")
    for name in ("data", "models", "outputs"):
        p = legacy / name
        expected = SOURCES[1][0] / name
        if not p.is_symlink() or p.resolve() != expected:
            raise RuntimeError(f"Unexpected active legacy link: {p}")
        target = SOURCES[1][1] / name
        p.unlink()
        p.symlink_to(target, target_is_directory=True)
        links[str(p)] = str(target)
    dump("migration_active_paths.json", {
        "status": "switched", "links": links,
        "store": str(SOURCES[0][1]), "historical_manifests": "unmodified",
        "data2_compatibility": "source_preserved_until_reproduction_then_one_root_alias_per_project",
    })


def clean():
    reproduction = json.loads((ROOT / "migration_reproduction.json").read_text())
    if reproduction["status"] != "passed" or not reproduction["storage_copy_predictions_bitwise_equal"]:
        raise RuntimeError("Migration reproduction has not passed")
    if not (ROOT / "migration_active_paths.json").exists():
        raise RuntimeError("Active paths have not switched")
    records = [json.loads(line) for line in (ROOT / "migration_verified.jsonl").read_text().splitlines()]
    expected = {r["source"] for r in records}
    actual = {r["source"] for r in inventory()}
    if actual != expected:
        raise RuntimeError("Source file collection changed since migration")
    processes = subprocess.check_output(["ps", "-eo", "uid,pid,args", "--width", "1000"], text=True)
    in_use = [line for line in processes.splitlines()
              if any(str(p) in line for p, _ in SOURCES) and "ps -eo" not in line]
    if in_use:
        dump("migration_cleanup_blocked.json", {"reason": "source_references_in_process_commands", "processes": in_use})
        raise RuntimeError("Project source is still referenced by a running process")
    # Verify every retained copy once more before deleting any source file.
    for row in records:
        source, target = Path(row["source"]), Path(row["target"])
        if source.lstat().st_uid != os.getuid() or target.lstat().st_uid != os.getuid():
            raise RuntimeError("Ownership changed")
        if row["symlink"] is not None:
            if not source.is_symlink() or os.readlink(source) != row["symlink"] or not target.is_symlink() or os.readlink(target) != row["symlink"]:
                raise RuntimeError("Symlink changed")
        elif source.stat().st_size != row["bytes"] or target.stat().st_size != row["bytes"] or sha(source) != row["sha256"] or sha(target) != row["sha256"]:
            raise RuntimeError(f"Source or retained copy changed: {source}")
    deleted = 0
    for row in records:
        source = Path(row["source"])
        root = next(p for p, _ in SOURCES if source.is_relative_to(p))
        if root.resolve() != root or not source.parent.resolve().is_relative_to(root):
            raise RuntimeError(f"Unsafe source path: {source}")
        source.unlink()
        if row["symlink"] is None:
            deleted += row["bytes"]
    for source, target in SOURCES:
        for base, dirs, files in os.walk(source, topdown=False, followlinks=False):
            if files:
                raise RuntimeError("Unexpected source file appeared")
            Path(base).rmdir()
        source.symlink_to(target, target_is_directory=True)
    scoped_usage = subprocess.check_output(
        ["du", "-sb", str(SOURCES[0][1])], text=True).strip()
    dump("migration_cleanup.json", {
        "status": "completed", "source_bytes_released_logical": deleted,
        "source_roots_now_single_aliases": {str(s): str(t) for s, t in SOURCES},
        "data1": "not_accessed", "original_manifests_and_logs": "retained_unchanged",
        "free_after": {str(p): shutil.disk_usage(p).free for p in (Path("/home/Data2"), Path("/home/Data3"))},
        "data3_total_apparent_bytes_including_history_and_current_round": int(scoped_usage.split()[0]),
    })


def finish():
    while not (ROOT / "migration_status.json").exists():
        time.sleep(20)
    activate()
    subprocess.run([__import__("sys").executable, "consequence_reproduce.py"], check=True)
    clean()
    subprocess.run([__import__("sys").executable, "consequence_pairs.py"], check=True)


def prune_completed_smoke_optimizers():
    """Keep completed smoke model exports and provenance; drop only old moments."""
    report_path = ROOT / "historical_optimizer_cleanup.json"
    if report_path.exists():
        if json.loads(report_path.read_text())["status"] != "completed":
            raise RuntimeError("Inspect historical optimizer cleanup before continuing")
        return
    cleanup = json.loads((ROOT / "migration_cleanup.json").read_text())
    if cleanup["status"] != "completed":
        raise RuntimeError("Finish verified migration before pruning optimizer copies")
    retained = SOURCES[1][1]
    verified = [json.loads(line) for line in (ROOT / "migration_verified.jsonl").read_text().splitlines()]
    processes = subprocess.check_output(["ps", "-eo", "pid,args", "--width", "1000"], text=True)
    removed, exports = [], []
    folders = []
    for arm in ("cure", "control"):
        run = retained / f"outputs/train_smoke_{arm}_pretrained"
        summary = json.loads((run / "result.json").read_text())
        if summary["steps_requested"] != 2 or summary["scope"] != "single-task pipeline validation; not a paper-scale comparison":
            raise RuntimeError("Historical smoke scope differs")
        if f"train_smoke_{arm}_pretrained" in processes:
            raise RuntimeError("A process still references the historical smoke")
        metadata = json.loads((retained / f"models/pilot/{arm}_step2.json").read_text())
        export = retained / metadata["target"]
        if sha(export) != metadata["sha256"]:
            raise RuntimeError("Retained inference export does not match its provenance")
        exports.append({"path": str(export), "sha256": metadata["sha256"],
                        "scope": summary["scope"], "steps": 2})
        folder = run / f"cosmos_policy/curewm_pilot/pilot_{arm}/checkpoints/iter_000000002/optim"
        if folder.resolve() != folder or not folder.is_relative_to(retained):
            raise RuntimeError("Unsafe optimizer target")
        rows = [r for r in verified if Path(r["target"]).is_relative_to(folder)]
        current = {str(p) for p in folder.rglob("*") if p.is_file() or p.is_symlink()}
        if current != {r["target"] for r in rows} or not rows:
            raise RuntimeError("Unexpected optimizer file collection")
        for row in rows:
            p = Path(row["target"])
            if p.is_symlink() or p.stat().st_uid != os.getuid() or p.stat().st_size != row["bytes"]:
                raise RuntimeError("Optimizer identity changed since complete pre-deletion hash verification")
            removed.append({"path": str(p), "bytes": row["bytes"], "sha256": row["sha256"],
                            "reason": "completed_two_step_smoke_no_restore_planned_current_scope_frozen_readouts"})
        folders.append(folder)
    # Only exact verified files from these two completed smoke optimizers.
    for row in removed:
        Path(row["path"]).unlink()
    for folder in folders:
        for base, _, files in os.walk(folder, topdown=False, followlinks=False):
            if files:
                raise RuntimeError("Unexpected file appeared during optimizer pruning")
            Path(base).rmdir()
    dump("historical_optimizer_cleanup.json", {
        "status": "completed", "removed": removed,
        "released_bytes": sum(r["bytes"] for r in removed), "retained_exports": exports,
        "retained": "model_DCP_weights_configs_logs_original_manifests_all_raw_data",
        "recovery_boundary": "old_two_step_optimizer_resume_intentionally_removed",
        "formal_CureWM_repair_checkpoint": "not_present_only_two_step_smoke_exports",
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("operation", choices=["migrate", "activate", "clean", "finish"])
    args = parser.parse_args()
    {"migrate": migrate, "activate": activate, "clean": clean, "finish": finish}[args.operation]()
