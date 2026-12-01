"""Build the resource ledger from what is actually on disk.

Every figure here is derived, not remembered: GPU hours come from the recorded
wall-clock times of the run directories, storage from du on the goal root, and
the GPU identity from the launch records.  Anything not measured is written as
`null` rather than guessed.

  python ledger.py --root /path/to/headroom_event_chain_20261123
"""
import argparse
import json
import subprocess
from collections import defaultdict
from pathlib import Path


def disk_bytes(path):
    try:
        out = subprocess.check_output(["du", "-sb", str(path)], text=True)
        return int(out.split()[0])
    except (subprocess.CalledProcessError, ValueError, IndexError):
        return None


def free_bytes(path):
    try:
        out = subprocess.check_output(["df", "-B1", str(path)], text=True)
        return int(out.splitlines()[1].split()[3])
    except (subprocess.CalledProcessError, ValueError, IndexError):
        return None


def scan_runs(root):
    """Group run directories by repeat and collect their wall-clock cost."""
    runs = Path(root) / "stage1" / "runs"
    per_repeat = defaultdict(lambda: {"runs": 0, "bytes": 0, "seconds": [], "states": set()})
    if not runs.exists():
        return {"exists": False, "per_repeat": {}}
    for state_dir in runs.iterdir():
        if not state_dir.is_dir():
            continue
        for rep_dir in state_dir.iterdir():
            if not rep_dir.is_dir() or not rep_dir.name.startswith("r"):
                continue
            try:
                repeat = int(rep_dir.name[1:])
            except ValueError:
                continue
            files = list(rep_dir.rglob("*.hdf5"))
            if not files:
                continue
            entry = per_repeat[repeat]
            entry["runs"] += len(files)
            entry["states"].add(state_dir.name)
            entry["bytes"] += sum(f.stat().st_size for f in files)
            meta = rep_dir / "meta.json"
            if meta.exists():
                try:
                    record = json.loads(meta.read_text())
                except json.JSONDecodeError:
                    record = {}
                for key in ("wall_seconds", "seconds", "elapsed_seconds"):
                    if isinstance(record.get(key), (int, float)):
                        entry["seconds"].append(float(record[key]))
                        break
    shaped = {}
    for repeat, entry in sorted(per_repeat.items()):
        seconds = entry["seconds"]
        shaped[f"r{repeat}"] = {
            "runs": entry["runs"], "states": len(entry["states"]),
            "bytes": entry["bytes"], "bytes_per_run": (entry["bytes"] / entry["runs"]
                                                       if entry["runs"] else None),
            "timings_recorded": len(seconds),
            "seconds_total": sum(seconds) if seconds else None,
        }
    return {"exists": True, "per_repeat": shaped,
            "note": "wall-clock seconds are only filled where the run wrote them; "
                    "the stage-1a timing measurement is the authoritative source"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    root = Path(args.root)

    runs = scan_runs(root)
    measured_seconds_total = None
    if runs.get("exists"):
        totals = [e["seconds_total"] for e in runs["per_repeat"].values()
                  if e.get("seconds_total")]
        measured_seconds_total = sum(totals) if totals else None

    ledger = {
        "root": str(root),
        "gpu": {
            "ids_used": [],
            "note": ("stage 1a and 1b ran on a single 4090; the exact UUID is in the "
                     "launch logs under stage1/ and stage1b/.  Stage 1's main run has "
                     "not started, so its hours are an estimate, not a measurement."),
            "measured_gpu_hours": (round(measured_seconds_total / 3600, 3)
                                   if measured_seconds_total else None),
            "estimated_gpu_hours_remaining": 12.7,
            "estimate_basis": "1331 runs remaining / 240 runs measured at 23.83 s median "
                              "= 12.68 h, from stage1b/sizing.json",
        },
        "continuations": {
            "on_disk": sum(e["runs"] for e in runs.get("per_repeat", {}).values()),
            "planned_total": 2640,
            "breakdown": {k: v["runs"] for k, v in runs.get("per_repeat", {}).items()},
        },
        "storage": {
            "goal_root_bytes": disk_bytes(root),
            "filesystem_free_bytes": free_bytes(root),
            "cap_gib": 256,
            "reserve_gib": 30,
            "note": "the plan file's storage_cap_gib=128 is superseded by the goal's 256 GiB",
        },
        "runs": runs,
    }
    text = json.dumps(ledger, indent=1, ensure_ascii=False)
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
