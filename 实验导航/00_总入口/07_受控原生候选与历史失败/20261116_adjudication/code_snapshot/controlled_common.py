"""Shared durable I/O and identities for collection, with no GPU imports."""
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import time
import uuid


def now():
    return datetime.now(timezone.utc).isoformat()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=False).encode()).hexdigest()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def rows(path):
    if not Path(path).exists():
        return []
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()
            if line.strip()]


def sync_directory(path):
    if os.name != "nt":
        fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def atomic_bytes(path, content):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".partial")
    with temporary.open("xb") as stream:
        stream.write(content)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)
    sync_directory(path.parent)


def dump(path, value):
    atomic_bytes(path, (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode())


def write_rows(path, values):
    atomic_bytes(path, "".join(json.dumps(v, ensure_ascii=False, allow_nan=False) + "\n"
                              for v in values).encode())


@contextmanager
def lock(path):
    """Use OS locks so a dead process never leaves a permanent owned lock."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as stream:
        if os.name == "nt":
            import msvcrt
            if path.stat().st_size == 0:
                stream.write(b"0")
                stream.flush()
            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl
            fcntl.flock(stream, fcntl.LOCK_EX)
        try:
            yield
        finally:
            if os.name == "nt":
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream, fcntl.LOCK_UN)


def append(path, value):
    path = Path(path)
    with lock(path.with_suffix(path.suffix + ".lock")):
        with path.open("ab") as stream:
            stream.write((json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n").encode())
            stream.flush()
            os.fsync(stream.fileno())


def code_identity(repository):
    repository = Path(repository)
    paths = sorted(repository.glob("controlled_*.py"))
    paths += sorted(repository.glob("test_controlled_*.py"))
    files = {p.name: sha(p) for p in paths}
    commit = subprocess.check_output(["git", "-C", str(repository), "rev-parse", "HEAD"], text=True).strip()
    patch = subprocess.check_output(["git", "-C", str(repository), "diff", "--binary"])
    return {"commit": commit, "tracked_patch_sha256": hashlib.sha256(patch).hexdigest(),
            "files": files, "collection_sha256": digest(files)}


def load_context(args):
    plan_path = Path(args.protocol).resolve()
    plan = read(plan_path)
    execution_path = Path(args.execution).resolve()
    execution = read(execution_path)
    if execution["plan_sha256"] != sha(plan_path):
        raise ValueError("Execution authorization is bound to a different plan")
    if execution.get("training") is not False or execution.get("final_test") is not False:
        raise ValueError("This entry point requires disabled training and final test")
    if set(execution["authorized_scope"]) != {
            "inventory", "code", "frozen_inference", "collection", "data_audit", "sync"}:
        raise ValueError("Unsupported execution scope")
    root = Path(args.data_root or plan["paths"]["output_root"])
    if root.is_symlink() or root.resolve() != root.absolute():
        raise ValueError("New data root must resolve to its explicit path")
    if str(root) != execution["data_root"]:
        raise ValueError("Data root differs from the authorized root")
    repository = Path(__file__).resolve().parent
    return {"plan": plan, "execution": execution, "root": root, "repository": repository,
            "protocol_path": str(plan_path), "execution_path": str(execution_path),
            "protocol_sha256": sha(plan_path), "execution_sha256": sha(execution_path),
            "code": code_identity(repository)}


def evidence(path):
    path = Path(path)
    return {"path": str(path.resolve()), "sha256": sha(path), "bytes": path.stat().st_size}


def identity(context):
    root = context["root"]
    frozen = root / "qa/collection_identity.json"
    if frozen.exists():
        saved = read(frozen)
        if saved.get("protocol_sha256") != context["protocol_sha256"]:
            raise ValueError("Frozen collection identity belongs to another protocol")
        return saved
    return {"protocol_sha256": context["protocol_sha256"],
            "execution_sha256": context["execution_sha256"],
            "collection_sha256": context["code"]["collection_sha256"],
            "sources_sha256": sha(root / "manifests/sources.json"),
            "assets_sha256": sha(root / "protocol/assets.json")}


def storage(root):
    import shutil
    seen = set()
    size = 0
    for directory, _, names in os.walk(root, followlinks=False):
        for name in names:
            path = Path(directory) / name
            if path.is_symlink():
                continue
            stat = path.stat()
            key = (stat.st_dev, stat.st_ino)
            if key not in seen:
                size += stat.st_size
                seen.add(key)
    disk = shutil.disk_usage(root)
    return {"retained_bytes": size, "filesystem_free_bytes": disk.free,
            "filesystem_total_bytes": disk.total, "distinct_files": len(seen)}


def gpu_snapshot(root, stage):
    identifier = uuid.uuid4().hex
    commands = [
        ["nvidia-smi"],
        ["nvidia-smi", "--query-gpu=index,uuid,name,memory.used,memory.total,utilization.gpu", "--format=csv,noheader,nounits"],
        ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,process_name,used_memory", "--format=csv,noheader,nounits"],
    ]
    outputs = [subprocess.check_output(cmd, text=True) for cmd in commands]
    record = {"id": identifier, "time": now(), "stage": stage, "commands": commands, "outputs": outputs}
    dump(root / "logs" / ("gpu_" + identifier + ".json"), record)
    occupied = {line.split(",")[0].strip() for line in outputs[2].splitlines() if line.strip()}
    available = []
    for line in outputs[1].splitlines():
        index, gpu_uuid, name, used, total, utilization = [s.strip() for s in line.split(",")]
        if gpu_uuid not in occupied and "4090" in name and float(utilization) == 0 and float(used) < 512:
            available.append({"index": index, "uuid": gpu_uuid, "total_mib": float(total)})
    return available, record


def resource_summary(context):
    root = context["root"]
    events = rows(root / "logs/resource_ledger.jsonl")
    jobs = {}
    for event in events:
        jobs.setdefault(event["job_id"], {}).update(event)
    caps = context["execution"]["gpu_hour_caps"]
    budgets = {stage: {"cap_hours": cap, "used_hours": 0., "reserved_hours": 0.}
               for stage, cap in caps.items()}
    for job in jobs.values():
        if not job.get("gpu_uuid") or job.get("parent_job_id"):
            continue
        budget = budgets[job["budget"]]
        if job.get("status") in ("completed", "failed", "stopped"):
            budget["used_hours"] += job["gpu_seconds"] / 3600
        else:
            # A stale heartbeat does not prove release of the device.
            budget["reserved_hours"] += max(job["reserved_seconds"], time.time() - job["start_epoch"]) / 3600
    for budget in budgets.values():
        budget["remaining_hours"] = budget["cap_hours"] - budget["used_hours"] - budget["reserved_hours"]
    result = {"time": now(), "budgets": budgets, "storage": storage(root),
              "cumulative_written_bytes": sum(e.get("new_bytes", 0) for e in events),
              "jobs": list(jobs.values()), "accounting": "parent_device_reservations_only_children_not_double_charged"}
    dump(root / "qa/resource_summary.json", result)
    return result


def reserve_job(context, stage, gpu, estimated_seconds):
    root = context["root"]
    budget = "full_collection" if stage == "collect-full" else "restore_and_pilot"
    with lock(root / "logs/budget.lock"):
        summary = resource_summary(context)
        if estimated_seconds > summary["budgets"][budget]["remaining_hours"] * 3600:
            raise RuntimeError("Insufficient remaining GPU budget")
        space = summary["storage"]
        if space["retained_bytes"] >= 128 * 2**30 or space["filesystem_free_bytes"] < 30 * 2**30:
            raise RuntimeError("Storage cap or free-space reserve reached")
        job = {"job_id": uuid.uuid4().hex, "parent_job_id": None, "stage": stage,
               "budget": budget, "host": socket.gethostname(), "gpu_uuid": gpu["uuid"],
               "gpu_index": gpu["index"], "pid": os.getpid(), "start_epoch": time.time(),
               "started_at": now(), "heartbeat": now(), "reserved_seconds": estimated_seconds,
               "status": "reserved", "storage_before": space["retained_bytes"],
               "output_root": str(root)}
        append(root / "logs/resource_ledger.jsonl", job)
    return job


def check_artifact(root, record):
    root = Path(root).resolve()
    for key in ("data", "manifest"):
        entry = record[key]
        path = (root / entry["path"]).resolve()
        if root not in path.parents or sha(path) != entry["sha256"]:
            raise ValueError("Committed artifact path/hash mismatch")
    return read(root / record["manifest"]["path"])


def committed(context):
    expected = identity(context)
    result = []
    for path in sorted((context["root"] / "manifests/commits").glob("*.json")):
        record = read(path)
        if record["identity"] != expected:
            raise ValueError("Committed artifact identity conflict")
        manifest = check_artifact(context["root"], record)
        if record["candidate_id"] != manifest["candidate_id"]:
            raise ValueError("Commit/manifest candidate ID mismatch")
        result.append((record, manifest))
    return result
