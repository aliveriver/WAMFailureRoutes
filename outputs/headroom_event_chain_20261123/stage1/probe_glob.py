"""Why did the staleness warning not appear when disk and file disagree by 132 runs?

make_report.py counts runs with glob("*/*/*.hdf5") under its own directory and compares with
info["runs"].  On disk there are 1430 files, the results file says 1298, so the warning should
have fired.  It did not, which means either the glob matched nothing or the two numbers were
equal at generation time -- and those have very different explanations.

This reproduces the exact expression make_report uses, on the server, and prints what it sees.
"""
from pathlib import Path

HERE = Path("/home/duankaidi/experence/WAMFailureRoutes/headroom_event_chain_20261123/stage1")
# correct path first
HERE = Path("/home/Data3/duankaidi/WAMFailureRoutes/headroom_event_chain_20261123/stage1")
runs = HERE / "runs"
print("runs dir:", runs, "exists:", runs.exists())

patterns = ["*/*/*.hdf5", "*/*/*/*.hdf5", "**/*.hdf5"]
for pat in patterns:
    hits = [p for p in runs.glob(pat) if not p.name.endswith(".partial.hdf5")]
    print(f"  glob {pat!r:16s} -> {len(hits)}")

kids = sorted(p for p in runs.iterdir() if p.is_dir())[:2]
for k in kids:
    subs = sorted(p for p in k.iterdir() if p.is_dir())
    print(f"  {k.name}: subdirs {[s.name for s in subs][:4]}")
    for s in subs[:1]:
        files = sorted(s.glob("*.hdf5"))[:2]
        print(f"    {s.name}: {[f.name for f in files]}")

print()
import json
info = json.loads((HERE / "dryrun_results.json").read_text())["info"]
print("results info runs:", info["runs"])
print("so the two counts differ now; the warning should fire on the next report build")
