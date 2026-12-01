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
    # This registry is the executable collection, including its audit entry points.
    # Local experiments must never silently change a running collection identity.
    names = (
        "controlled_audit.py", "controlled_common.py", "controlled_consequence.py",
        "controlled_contracts.py", "controlled_cpu_audit.py", "controlled_features.py",
        "controlled_image_diagnostic.py", "controlled_independent.py",
        "controlled_inventory.py", "controlled_metadata_audit.py", "controlled_model.py",
        "controlled_preview.py", "controlled_restore.py", "controlled_runtime.py",
        "controlled_schema_audit.py", "spatial_revision.py",
    )
    paths = [repository / name for name in sorted(names)]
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
    expected_scope = {"inventory", "code", "frozen_inference", "collection", "data_audit", "sync"}
    scope = set(execution.get("authorized_scope", []))
    if execution.get("execution_authorized"):
        if scope != expected_scope:
            raise ValueError("Authorized execution has an incomplete or unsupported scope")
    elif not scope <= expected_scope:
        raise ValueError("Blocked execution contains an unsupported scope")
    root = Path(args.data_root or plan["paths"]["server_data_root"])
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
    frozen = Path(context["execution"].get("identity_path", root / "qa/collection_identity.json"))
    if frozen.exists():
        saved = read(frozen)
        if saved.get("protocol_sha256") != context["protocol_sha256"]:
            raise ValueError("Frozen collection identity belongs to another protocol")
        return saved
    sources_path = root / "manifests/sources.json"
    structure_path = root / "manifests/source_hdf5_structure.json"
    asset_manifest = root / "protocol/asset_manifest.json"
    return {"protocol_sha256": context["protocol_sha256"],
            "execution_sha256": context["execution_sha256"],
            "collection_sha256": context["code"]["collection_sha256"],
            "sources_sha256": sha(sources_path),
            "source_structure_sha256": sha(structure_path),
            "asset_manifest_sha256": sha(asset_manifest) if asset_manifest.exists() else None}


def committed_identity_rows(context):
    """Return committed records grouped by their immutable collection identity."""
    root = context["root"]
    groups = {}
    for path in sorted((root / "manifests/commits").glob("*.json")):
        record = read(path)
        value = json.dumps(record["identity"], sort_keys=True, separators=(",", ":"))
        groups.setdefault(value, {"identity": record["identity"], "records": []})["records"].append(record)
    return list(groups.values())


def parent_pilot_identity(context):
    """Recover the immutable identity of the already committed pilot."""
    groups = {}
    root = context["root"]
    for path in sorted((root / "manifests/commits").glob("*.json")):
        record = read(path)
        manifest = read(root / record["manifest"]["path"])
        if not manifest.get("pilot"):
            continue
        value = json.dumps(record["identity"], sort_keys=True, separators=(",", ":"))
        groups.setdefault(value, {"identity": record["identity"], "records": []})["records"].append(record)
    if len(groups) != 1:
        raise ValueError("Pilot commits must have exactly one parent identity")
    parent = next(iter(groups.values()))
    expected = context["execution"].get("parent_execution_sha256")
    if expected and parent["identity"].get("execution_sha256") != expected:
        raise ValueError("Pilot identity does not match extension parent execution")
    if parent["identity"].get("protocol_sha256") != context["protocol_sha256"]:
        raise ValueError("Pilot identity belongs to another protocol")
    return parent


def extension_identities(context):
    """Return the current extension identity and the immutable pilot parent."""
    current = identity(context)
    parent = parent_pilot_identity(context)
    if current["execution_sha256"] == parent["identity"].get("execution_sha256"):
        raise ValueError("Extension execution must differ from pilot execution")
    for key in ("protocol_sha256", "sources_sha256", "source_structure_sha256", "asset_manifest_sha256"):
        if current.get(key) != parent["identity"].get(key):
            raise ValueError(f"Pilot and extension {key} differ")
    return {"pilot": parent["identity"], "extension": current}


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
    caps = context["plan"]["resources"]["gpu_hour_caps"]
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
        budget["remaining_hours"] = (None if budget["cap_hours"] is None else
                                      budget["cap_hours"] - budget["used_hours"] - budget["reserved_hours"])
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
        remaining = summary["budgets"][budget]["remaining_hours"]
        if remaining is not None and estimated_seconds > remaining * 3600:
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


def normalize_source_row(row):
    """Normalize the frozen LIBERO-Spatial manifest without legacy fallbacks."""
    required = ("task", "source_demo", "source_path", "bddl_path", "xml_sha256",
                "initial_state_sha256", "source_group", "partition", "pilot")
    missing = [key for key in required if key not in row]
    if missing:
        raise ValueError(f"LIBERO-Spatial source row is missing fields: {missing}")
    result = dict(row)
    result["demo"] = result["source_demo"]
    result["split"] = result["partition"]
    result["source_demo_id"] = result.get("source_demo_id", f"{result['task']}/{result['source_demo']}")
    return result


def collection_source_selection(root, source_manifest, stage):
    """Select only the frozen formal source groups for a collection stage.

    The source inventory contains 500 rows because it preserves the complete
    official demonstration inventory.  Only the 80 rows listed in the frozen
    partition manifest belong to the formal collection.  Pilot rows are
    already committed and therefore excluded from the extension stage.
    """
    partition_path = Path(root) / "manifests/partition_manifest.json"
    partition_manifest = read(partition_path)
    if partition_manifest.get("status") != "ASSIGNED_FROM_FROZEN_SOURCE_MANIFEST":
        raise ValueError("Partition manifest is not an assigned frozen manifest")
    formal_rows = partition_manifest.get("rows", [])
    formal_groups = [row.get("source_group") for row in formal_rows]
    if len(formal_rows) != 80 or None in formal_groups or len(set(formal_groups)) != 80:
        raise ValueError("Partition manifest must contain exactly 80 unique formal source groups")

    rows_by_group = {}
    duplicate_groups = []
    for row in source_manifest.get("rows", []):
        normalized = normalize_source_row(row)
        group = normalized["source_group"]
        if group in rows_by_group:
            duplicate_groups.append(group)
        rows_by_group[group] = normalized
    if duplicate_groups:
        raise ValueError(f"Source inventory contains duplicate source groups: {sorted(set(duplicate_groups))}")

    missing_groups = sorted(set(formal_groups) - set(rows_by_group))
    if missing_groups:
        raise ValueError(f"Formal partition groups are missing from source inventory: {missing_groups}")
    formal = [rows_by_group[group] for group in formal_groups]
    unassigned_formal = sorted({row["source_group"] for row in formal
                                if row["partition"] == "unassigned"})
    if unassigned_formal:
        raise ValueError("Formal partition includes unassigned source groups")

    pilot = [row for row in formal if row["pilot"]]
    if len(pilot) != 20 or len({row["source_group"] for row in pilot}) != 20:
        raise ValueError("Frozen pilot selection must contain exactly 20 unique source groups")
    if any(row["partition"] != "fit" for row in pilot):
        raise ValueError("Pilot source groups must all belong to fit")

    if stage == "collect-pilot":
        selected = pilot
    elif stage == "collect-full":
        selected = [row for row in formal if not row["pilot"]]
    else:
        raise ValueError(f"Unsupported collection source selection stage: {stage}")
    selected_groups = {row["source_group"] for row in selected}
    report = {
        "formal_groups": len(formal),
        "pilot_groups": len(pilot),
        "selected_groups": len(selected_groups),
        "selected_rows": len(selected),
        "duplicate_groups": len(set(duplicate_groups)),
        "unassigned_groups": len(unassigned_formal),
        "pilot_groups_recollected": len(selected_groups & {row["source_group"] for row in pilot})
            if stage == "collect-full" else 0,
        "formal_partition_counts": {
            name: sum(row["partition"] == name for row in formal)
            for name in ("fit", "validation", "calibration", "development")
        },
        "selected_partition_counts": {
            name: sum(row["partition"] == name for row in selected)
            for name in ("fit", "validation", "calibration", "development")
        },
        "selected_source_groups": sorted(selected_groups),
        "pilot_source_groups": sorted(row["source_group"] for row in pilot),
        "unassigned_inventory_groups": sum(row["partition"] == "unassigned"
                                            for row in rows_by_group.values()),
        "partition_manifest_sha256": sha(partition_path),
    }
    return selected, report


def protocol_seed(context):
    return int(context["plan"]["collection"]["protocol_seed"])


def target_body_name(source):
    """Read the object of interest from the official task BDDL."""
    import re
    text = Path(source["bddl_path"]).read_text(encoding="utf-8")
    match = re.search(r"\(:obj_of_interest\s+([^\s\)]+)", text)
    if not match:
        raise ValueError(f"Cannot find BDDL object of interest for {source['task']}")
    return match.group(1) + "_main"
