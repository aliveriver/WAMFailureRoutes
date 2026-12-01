"""The collector DOES record wall-clock seconds -- in a log, not in the HDF5.

probe_attrs found 'seconds': time.time() - started in repeated_continuation.py, so the timing
exists; the run files just do not carry it.  That means the ledger's measured_gpu_hours can be
filled from the log rather than estimated from the pilot median, which is the difference
between a measurement and a projection.  This reads whatever run log the collector wrote.
"""
import json
from pathlib import Path

HERE = Path("/home/Data3/duankaidi/WAMFailureRoutes/headroom_event_chain_20261123/stage1")
parent = HERE.parent

candidates = sorted(list(HERE.glob("*run*.json")) + list(parent.glob("*run*.json"))
                    + list(HERE.glob("*log*.json")) + list(parent.glob("*log*.json")))
print("candidate logs:")
for c in candidates:
    print(f"  {c.name}  {c.stat().st_size} bytes")
print()

total_seconds = 0.0
total_runs = 0
for c in candidates:
    try:
        data = json.loads(c.read_text(encoding="utf-8"))
    except Exception as exc:
        print(f"{c.name}: unreadable ({exc})")
        continue
    if not isinstance(data, list):
        print(f"{c.name}: top level is {type(data).__name__}, not a list")
        continue
    secs = [d.get("seconds") for d in data if isinstance(d, dict) and d.get("seconds") is not None]
    print(f"{c.name}: {len(data)} entries, {len(secs)} with seconds")
    if secs:
        import statistics as st
        print(f"  total {sum(secs)/3600:.2f} h   median {st.median(secs):.2f} s   "
              f"min {min(secs):.2f}   max {max(secs):.2f}")
        total_seconds += sum(secs)
        total_runs += len(secs)
print()
if total_runs:
    print(f"ACROSS ALL LOGS: {total_runs} timed runs, {total_seconds/3600:.2f} GPU-busy hours")
    print("This is a measurement, not the 12.7 h projection the ledger currently carries.")
else:
    print("No log carries per-run seconds, so busy time still cannot be measured; the pilot")
    print("median remains an estimate and the ledger must say so.")
