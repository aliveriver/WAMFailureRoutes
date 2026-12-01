"""The resource ledger is stale: it describes 240 runs while 1379 are on disk.

Section 9 requires per-stage GPU start/stop times, card UUID, continuation counts, wall clock
and storage delta.  The ledger currently says measured_gpu_hours is null, records only r1-r3,
and reports timings_recorded = 0 for every repeat -- so the wall-clock column section 9 asks
for has never been filled from the runs that actually exist.

Rather than estimate from the pilot median, this reads the timestamps the collector wrote into
each HDF5 and sums the per-run durations.  Sum of durations is GPU-busy time, which is what the
ledger is for; it is not elapsed wall clock, and the difference (queueing, restarts, the hours
lost to other users' jobs) is only recoverable from the launch logs, so that part is reported as
unavailable rather than guessed.
"""
import json
import sys
from datetime import datetime
from pathlib import Path

import h5py

HERE = Path("/home/Data3/duankaidi/WAMFailureRoutes/headroom_event_chain_20261123/stage1")
LEDGER = HERE.parent / "RESOURCE_LEDGER.json"


def run_seconds(path):
    """Duration from the timestamps inside one run file, if the collector wrote them."""
    try:
        with h5py.File(path, "r") as f:
            attrs = dict(f.attrs)
            meta = {}
            if "meta" in f:
                for k in f["meta"].attrs:
                    meta[k] = f["meta"].attrs[k]
            for source in (attrs, meta):
                start = source.get("started_at") or source.get("start_time")
                end = source.get("finished_at") or source.get("end_time")
                if start is not None and end is not None:
                    try:
                        a = datetime.fromisoformat(str(start))
                        b = datetime.fromisoformat(str(end))
                        return (b - a).total_seconds()
                    except Exception:
                        continue
            # fall back to a per-step timing array if one exists
            for key in ("timings", "meta/step_seconds"):
                if key in f:
                    arr = f[key][()]
                    if getattr(arr, "size", 0):
                        return float(arr.sum())
    except Exception:
        return None
    return None


def main():
    runs = sorted(p for p in (HERE / "runs").glob("*/r*/*_rep*.hdf5")
                  if not p.name.endswith(".partial.hdf5"))
    per_repeat = {}
    total_bytes = 0
    total_seconds = 0.0
    timed = 0
    for path in runs:
        rep = path.parent.name
        size = path.stat().st_size
        total_bytes += size
        entry = per_repeat.setdefault(rep, {"runs": 0, "bytes": 0, "states": set(),
                                            "timed": 0, "seconds": 0.0})
        entry["runs"] += 1
        entry["bytes"] += size
        entry["states"].add(path.parent.parent.name)
        secs = run_seconds(path)
        if secs is not None:
            entry["timed"] += 1
            entry["seconds"] += secs
            total_seconds += secs
            timed += 1

    out = {}
    for rep in sorted(per_repeat, key=lambda s: int(s.lstrip("r")) if s.lstrip("r").isdigit() else 0):
        e = per_repeat[rep]
        out[rep] = {"runs": e["runs"], "states": len(e["states"]), "bytes": e["bytes"],
                    "bytes_per_run": e["bytes"] / e["runs"] if e["runs"] else None,
                    "timings_recorded": e["timed"],
                    "seconds_total": e["seconds"] if e["timed"] else None}

    print(f"{'repeat':>7s} {'runs':>6s} {'states':>7s} {'MiB/run':>9s} {'timed':>7s} "
          f"{'seconds':>10s}")
    for rep, e in out.items():
        mib = None if e["bytes_per_run"] is None else e["bytes_per_run"] / 1048576
        secs = "-" if e["seconds_total"] is None else f"{e['seconds_total']:.0f}"
        print(f"{rep:>7s} {e['runs']:6d} {e['states']:7d} "
              f"{('-' if mib is None else f'{mib:.2f}'):>9s} {e['timings_recorded']:7d} "
              f"{secs:>10s}")

    print()
    print(f"runs on disk          : {len(runs)}")
    print(f"bytes on disk         : {total_bytes / 2**30:.2f} GiB")
    print(f"runs with a timestamp : {timed}")
    print()
    if timed == 0:
        print("No run file carries a start/finish timestamp or a per-step timing array, so")
        print("GPU-busy time cannot be measured from the data.  The pilot median (23.83 s) is an")
        print("estimate, and must be labelled as one -- it was measured on a different batch.")
    else:
        print(f"GPU-busy seconds from run files: {total_seconds:.0f} "
              f"({total_seconds / 3600:.2f} h) over {timed} timed runs")
        print("That is busy time, not elapsed wall clock: queueing, restarts and the hours")
        print("lost while other users held the cards are only in the launch logs.")

    ledger = json.loads(LEDGER.read_text(encoding="utf-8")) if LEDGER.exists() else {}
    ledger["runs"] = {"per_repeat": out, "total_runs": len(runs),
                      "total_bytes": total_bytes, "runs_timed": timed,
                      "busy_seconds": total_seconds if timed else None,
                      "note": ("rebuilt from the run files; busy time is the sum of per-run "
                               "durations, elapsed wall clock is not recoverable from the data")}
    ledger["continuations"] = {"on_disk": len(runs), "planned_total": 2640,
                               "breakdown": {k: v["runs"] for k, v in out.items()}}
    ledger["storage"] = {"goal_root_bytes": total_bytes,
                         "cap_gib": 256, "reserve_gib": 30,
                         "note": "the plan file's storage_cap_gib=128 is superseded by 256 GiB"}
    if timed:
        ledger["gpu"] = {"measured_gpu_hours": total_seconds / 3600,
                         "basis": f"sum of per-run durations over {timed} runs",
                         "note": "busy time only; elapsed wall clock is in the launch logs"}
    LEDGER.write_text(json.dumps(ledger, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print()
    print(f"ledger updated: {LEDGER}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
