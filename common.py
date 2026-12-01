"""Small shared utilities; every result refers to immutable inputs and code."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

ROOT = Path(__file__).resolve().parent
LEGACY = Path(os.environ.get("WAM_LEGACY", "/home/duankaidi/expierence/CureWM"))
STORE = Path(os.environ.get("WAM_STORE", "/home/Data3/duankaidi/WAMFailureRoutes"))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(2**20), b""):
            h.update(b)
    return h.hexdigest()


def read_jsonl(path):
    with Path(path).open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def dump(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n")
    tmp.replace(path)


def log(event, **kw):
    STORE.mkdir(parents=True, exist_ok=True)
    record = {"event": event, "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), **kw}
    with (STORE / "runs.jsonl").open("a") as f:
        f.write(json.dumps(record) + "\n")
        f.flush()
        os.fsync(f.fileno())
    print(json.dumps(record), flush=True)


def version():
    return {
        "commit": subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip(),
        "files": {p.name: sha(p) for p in sorted(ROOT.glob("*.py"))},
    }


def split(row):
    return "eval" if row["split"] == "evaluation" else row["split"]


def source(row):
    return (row["task"], row["source_demo_id"])


def allowed_queries():
    """Filter metadata before any artifact/HDF5 open; never read test contents."""
    jobs = [r for r in read_jsonl(LEGACY / "configs/diagnosis_full.jsonl")
            if r.get("experiment") == "E0_E1" and split(r) in ("train", "eval")]
    assignment = {}
    for r in jobs:
        old = assignment.setdefault(source(r), split(r))
        if old != split(r):
            raise RuntimeError("Source leaks across splits")
    return jobs
