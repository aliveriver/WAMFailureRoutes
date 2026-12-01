"""Fill the ledger's GPU hours from the run logs, which is where the timing actually lives.

The HDF5 files carry no timestamp, so rebuild_ledger could only count runs and bytes.  But
repeated_continuation.py writes 'seconds': time.time() - started into a log, and main_runs.json
/ pilot_runs.json hold 7 batch records totalling 5.91 h of measured GPU-busy time.

That distinction matters for section 9: the ledger currently carries a 12.7 h PROJECTION from
the pilot median.  A projection and a measurement answer different questions, and reporting the
projection in the field named measured_gpu_hours would be the kind of quiet substitution this
whole session has been finding.  Both are kept, each with its basis.
"""
import json
import statistics as st
from pathlib import Path

HERE = Path("/home/Data3/duankaidi/WAMFailureRoutes/headroom_event_chain_20261123/stage1")
LEDGER = HERE.parent / "RESOURCE_LEDGER.json"

LOGS = ["main_runs.json", "pilot_runs.json"]


def main():
    batches = []
    total = 0.0
    timed_runs = 0
    for name in LOGS:
        path = HERE / name
        if not path.exists():
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        for entry in data:
            secs = entry.get("seconds")
            if secs is None:
                continue
            batches.append({"log": name, "label": entry.get("label") or entry.get("name"),
                            "seconds": secs, "runs": entry.get("runs"),
                            "started_at": entry.get("started_at")})
            total += secs
            timed_runs += 1

    print(f"{'log':18s} {'label':22s} {'hours':>8s} {'runs':>6s}")
    for b in batches:
        print(f"{b['log']:18s} {str(b['label'])[:22]:22s} {b['seconds']/3600:8.2f} "
              f"{str(b['runs']):>6s}")
    print()
    print(f"measured GPU-busy time: {total/3600:.2f} h across {timed_runs} batch records")
    if batches:
        med = st.median([b["seconds"] for b in batches])
        print(f"batch median: {med/3600:.2f} h   min {min(b['seconds'] for b in batches)/3600:.2f} h"
              f"   max {max(b['seconds'] for b in batches)/3600:.2f} h")

    ledger = json.loads(LEDGER.read_text(encoding="utf-8")) if LEDGER.exists() else {}
    gpu = ledger.get("gpu") or {}
    gpu["measured_gpu_hours"] = total / 3600 if timed_runs else None
    gpu["measurement_basis"] = (
        f"sum of per-batch 'seconds' from {', '.join(LOGS)} ({timed_runs} batch records); "
        "repeated_continuation.py writes time.time()-started into its log, not into the HDF5")
    gpu["batches"] = [{"log": b["log"], "label": b["label"], "hours": b["seconds"] / 3600,
                       "runs": b["runs"]} for b in batches]
    gpu["note"] = (
        "measured_gpu_hours is busy time summed from the logs.  estimated_gpu_hours_remaining "
        "is a projection from the pilot median and is NOT a measurement; the two are kept "
        "separate on purpose.  Elapsed wall clock -- including time lost while other users held "
        "the cards -- is not recoverable from either source.")
    # The projection was written once when the disk held 1306 runs and never recomputed, so it
    # kept claiming 1331 runs remained after most of them had landed.  A stale extrapolation
    # displayed beside a fresh measurement is worse than no extrapolation: both look current.
    # Recompute it from the run count THIS script reads, using the measured per-run mean rather
    # than the pilot median (the pilot ran shorter trajectories, so its median is optimistic).
    cont = ledger.get("continuations") or {}
    on_disk = cont.get("on_disk")
    planned = cont.get("planned_total")
    timed = gpu.get("batches") or []
    per_run = None
    if timed and on_disk:
        tot_h = sum(b["hours"] for b in timed)
        if tot_h > 0 and on_disk > 0:
            per_run = tot_h * 3600.0 / on_disk
    if per_run and isinstance(on_disk, int) and isinstance(planned, int) and planned > on_disk:
        remaining = planned - on_disk
        gpu["estimated_gpu_hours_remaining"] = remaining * per_run / 3600.0
        gpu["estimate_basis"] = (
            f"{remaining} runs remaining x {per_run:.1f} s/run, where the per-run mean is "
            f"measured_gpu_hours / runs-on-disk = {gpu['measured_gpu_hours']:.2f} h / {on_disk}. "
            "Derived from the same batch logs as the measurement, so it is a projection from "
            "measured throughput rather than from the pilot median.")
    elif isinstance(on_disk, int) and isinstance(planned, int) and planned <= on_disk:
        gpu["estimated_gpu_hours_remaining"] = 0.0
        gpu["estimate_basis"] = "collection complete; nothing remaining to project"
    ledger["gpu"] = gpu
    LEDGER.write_text(json.dumps(ledger, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print()
    print(f"ledger updated: measured={gpu['measured_gpu_hours']:.2f} h, "
          f"projection {gpu.get('estimated_gpu_hours_remaining')} h "
          f"(recomputed from {on_disk}/{planned} runs)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
