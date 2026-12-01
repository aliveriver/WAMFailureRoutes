"""Does every continuation run the full remaining horizon, and is storage on track?

Section 2.1: continuations are NOT truncated on success; every trajectory runs to the
episode limit, so steps = 220 - decision_step.  The event window depends on this:
if a run stopped early, its events would be measured over a shorter window than r=0,
and rho would compare two different horizons rather than the same one twice.

load_trace already checks len(actions) == metadata["steps"], which only proves the file
is self-consistent -- not that steps is the right number.  This checks the horizon
itself, plus the per-run bytes so the storage projection can be checked against the
256 GiB cap with real numbers instead of the pilot extrapolation.
"""
import json
import sys
from collections import Counter
from pathlib import Path

import h5py

HERE = Path("/home/Data3/duankaidi/WAMFailureRoutes/headroom_event_chain_20261123/stage1")
EPISODE_LIMIT = 220
CAP_GIB = 256.0
RESERVE_GIB = 30.0


def du(path):
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def main():
    runs = sorted((HERE / "runs").glob("*/r*/*_rep*.hdf5"))
    if not runs:
        print("no runs")
        return 1
    print(f"runs on disk: {len(runs)}")

    bad = []
    terminations = Counter()
    steps_by_dec = {}
    sizes = []
    for path in runs:
        with h5py.File(path, "r") as handle:
            meta = json.loads(handle.attrs["metadata"])
        steps = meta["steps"]
        dec = meta["decision_step"]
        expected = EPISODE_LIMIT - dec
        terminations[meta.get("termination")] += 1
        steps_by_dec.setdefault(dec, Counter())[steps] += 1
        if steps != expected:
            bad.append({"file": path.name, "decision_step": dec, "steps": steps,
                        "expected": expected})
        sizes.append(path.stat().st_size)

    print(f"termination values: {dict(terminations)}")
    print()
    print("steps observed per decision_step:")
    for dec in sorted(steps_by_dec):
        observed = dict(steps_by_dec[dec])
        print(f"  decision_step={dec:3d} expected={EPISODE_LIMIT - dec:3d} observed={observed}")

    print()
    print(f"runs whose steps != {EPISODE_LIMIT} - decision_step : {len(bad)}")
    for row in bad[:5]:
        print("   ", row)

    sizes.sort()
    median_mb = sizes[len(sizes) // 2] / 1e6
    total_gib = sum(sizes) / 1024 ** 3
    per_run_mb = sum(sizes) / len(sizes) / 1e6
    remaining_runs = 1640 - len(runs)
    projected_gib = total_gib + remaining_runs * per_run_mb / 1024
    import shutil
    usage = shutil.disk_usage("/home/Data3")
    free_gib = usage.free / 1024 ** 3

    print()
    print(f"median file size  : {median_mb:.2f} MB")
    print(f"mean   file size  : {per_run_mb:.2f} MB")
    print(f"runs written      : {total_gib:.2f} GiB")
    print(f"projected at 1640 : {projected_gib:.2f} GiB   (cap {CAP_GIB} GiB)")
    print(f"free on /home/Data3: {free_gib:.1f} GiB   (reserve {RESERVE_GIB} GiB)")
    ok_cap = projected_gib <= CAP_GIB
    ok_reserve = free_gib >= RESERVE_GIB
    print(f"within cap: {ok_cap}   reserve kept: {ok_reserve}")

    out = {"runs": len(runs), "terminations": dict(terminations),
           "horizon_violations": bad[:20], "n_horizon_violations": len(bad),
           "median_mb": median_mb, "mean_mb": per_run_mb,
           "written_gib": total_gib, "projected_gib": projected_gib,
           "cap_gib": CAP_GIB, "free_gib": free_gib,
           "within_cap": ok_cap, "reserve_kept": ok_reserve}
    (HERE / "horizon_storage_check.json").write_text(
        json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0 if not bad and ok_cap and ok_reserve else 1


if __name__ == "__main__":
    sys.exit(main())
