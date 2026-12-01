"""Does the whole stage-1 chain survive the real files, end to end?

run_analysis -> gate -> build_report was only ever exercised on the K=3 pilot.  The
real data has K=8, 70 states, 500-odd files on disk and a partial r=4 column.  A crash
in any of those steps would surface only after all 1640 runs finished, which is the
worst possible time to discover it.

This runs the three steps against whatever is on disk right now, with a distinct label
and output name so nothing overwrites the pilot or the eventual main result.  It
checks the chain completes, and that every section the goal mandates is present --
without reading the numbers themselves.
"""
import subprocess
import sys
from pathlib import Path

HERE = Path("/srv/wam/data/WAMFailureRoutes/headroom_event_chain_20261123/stage1")
PY = "/srv/wam/code/WAMFailureRoutes/.venv/bin/python"


def run(args, label):
    print(f"--- {label}")
    result = subprocess.run(args, cwd=str(HERE), capture_output=True, text=True)
    tail = (result.stdout or "").strip().splitlines()[-6:]
    for line in tail:
        print("   ", line)
    if result.returncode != 0:
        print("    FAILED rc=", result.returncode)
        print("   ", (result.stderr or "").strip().splitlines()[-12:])
    return result.returncode


def main():
    results = HERE / "dryrun_results.json"
    gate = HERE / "dryrun_gate.json"
    report = HERE / "dryrun_report.md"

    rc1 = run([PY, "run_analysis.py",
               "--root", str(HERE),
               "--protocol", "protocol.json",
               "--manifest", "../stage0/candidates.json",
               "--heights", "../stage0/events/initial_heights.json",
               "--inblock", "../stage0/events/events_r0.csv",
               "--out", str(results)], "run_analysis")
    if rc1 != 0:
        return 1

    rc2 = run([PY, "gate.py",
               "--root", str(HERE),
               "--protocol", "protocol.json",
               "--manifest", "../stage0/candidates.json",
               "--heights", "../stage0/events/initial_heights.json",
               "--results", str(results),
               "--out", str(gate)], "gate")
    if rc2 != 0:
        return 1

    rc3 = run(["bash", "build_report.sh", "dryrun", str(results), str(gate), str(report)],
              "build_report")
    if rc3 != 0:
        return 1

    # every section the goal mandates must be present in the rendered report
    text = report.read_text(encoding="utf-8")
    required = {
        "重抽比例表": "重抽比例",
        "O1/Oin/OL/RL": "R^L",
        "预算曲线": "预算曲线",
        "决策时刻分桶": "分桶",
        "块内预测效度": "块内",
        "与原文 98% 对照": "98",
        "加权总体": "加权",
    }
    print("\nreport sections:")
    missing = []
    for name, needle in required.items():
        ok = needle in text
        print(f"  {'ok  ' if ok else 'MISS'} {name}")
        if not ok:
            missing.append(name)

    print(f"\nreport bytes: {len(text.encode('utf-8'))}")
    print("chain completed:", not missing)
    return 0 if not missing else 1


if __name__ == "__main__":
    sys.exit(main())
