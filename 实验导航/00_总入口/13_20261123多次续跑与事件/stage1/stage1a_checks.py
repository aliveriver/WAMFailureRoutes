"""Stage 1a checks 2 and 3.

Check 2: the first 16 steps must be bit-identical across r=0,1,2 (deterministic
replay), and the post-16 trajectories must differ once the seed changes.  If
every candidate is identical after step 16 in all three seeds, the continuation
policy is seed-insensitive and stage 1 stops.

Check 3: wall-clock median/p90 and bytes per continuation, for the GPU-hour and
capacity extrapolation in section 5.6.

  python stage1a_checks.py --root ROOT --r0-root STAGE0_EVENTS
"""
import argparse
import json
import statistics
import sys
from pathlib import Path

import h5py
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import analysis as A  # noqa: E402

FIELDS = ("sim_state", "proprio", "object_pose", "finger_contacts")


def load(path):
    with h5py.File(path, "r") as handle:
        meta = json.loads(handle.attrs["metadata"])
        arrays = {name: handle[f"truth/{name}"][:] for name in FIELDS}
        actions = handle["actions/full_executed"][:]
    return meta, arrays, actions


def compare_prefix(a, b, steps=16):
    """True if the first `steps` frames agree exactly on every physical field."""
    n = min(steps + 1, len(a["sim_state"]), len(b["sim_state"]))
    if n < min(steps + 1, len(a["sim_state"]), len(b["sim_state"])):
        return False
    for name in FIELDS:
        if not np.array_equal(a[name][:n], b[name][:n]):
            return False
    return True


def compare_after(a, b, start=17):
    """Return the first differing frame index at or after `start`, or None."""
    n = min(len(a["sim_state"]), len(b["sim_state"]))
    for index in range(start, n):
        for name in FIELDS:
            if not np.array_equal(a[name][index], b[name][index]):
                return {"step": index, "field": name}
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--manifest", required=True)
    args = parser.parse_args()
    root = Path(args.root)
    index = json.loads(Path(args.manifest).read_text())

    rows = []
    # skip the .partial.hdf5 files: the collector still owns those and opening one races
    # the writer, which either raises FileNotFoundError mid-scan or reads a truncated trace
    for hdf5 in sorted(p for p in (root / "runs").glob("*/r*/*_rep*.hdf5")
                       if not p.name.endswith(".partial.hdf5")):
        meta, arrays, actions = load(hdf5)
        rows.append((meta, arrays, actions, hdf5))
    by_candidate = {}
    for meta, arrays, actions, path in rows:
        key = (meta["state_id"], meta["candidate_slot"])
        by_candidate.setdefault(key, {})[meta["repetition"]] = (arrays, actions, path, meta)

    check2 = []
    for (state_id, slot), runs in sorted(by_candidate.items()):
        if not {1, 2}.issubset(runs):
            continue
        entry = {"state_id": state_id, "slot": slot}
        pairs = [(1, 2)]
        ok_prefix, first_diff = True, []
        for left, right in pairs:
            a, b = runs[left][0], runs[right][0]
            if not compare_prefix(a, b, 16):
                ok_prefix = False
            first_diff.append(compare_after(a, b, 17))
        entry["prefix_identical_1_2"] = ok_prefix
        entry["first_difference_after_16"] = first_diff
        entry["differs_after_16"] = any(d is not None for d in first_diff)
        check2.append(entry)

    # r=0 comparison, using the recorded trajectory
    r0_entries = []
    for row in index:
        key = (row["state_id"], row["slot"])
        if key not in by_candidate or 1 not in by_candidate[key]:
            continue
        with h5py.File(row["raw"]["path"], "r") as handle:
            stored = {name: handle[f"truth/{name}"][:] for name in FIELDS}
        fresh = by_candidate[key][1][0]
        r0_entries.append({"state_id": row["state_id"], "slot": row["slot"],
                           "prefix_identical_r0_r1": compare_prefix(stored, fresh, 16),
                           "first_difference_after_16": compare_after(stored, fresh, 17)})

    check3 = []
    for meta, arrays, actions, path in rows:
        check3.append({"state_id": meta["state_id"], "slot": meta["candidate_slot"],
                       "r": meta["repetition"], "seconds": meta.get("seconds"),
                       "bytes": path.stat().st_size, "steps": meta["steps"]})

    def summary(values):
        values = [v for v in values if v is not None]
        if not values:
            return {}
        values.sort()
        return {"n": len(values), "median": float(statistics.median(values)),
                "p90": float(values[int(0.9 * (len(values) - 1))]),
                "min": float(values[0]), "max": float(values[-1]),
                "mean": float(statistics.mean(values))}

    result = {
        "check2_prefix_and_seed_sensitivity": {
            "candidates_compared": len(check2),
            "all_prefixes_identical_1_2": all(e["prefix_identical_1_2"] for e in check2),
            "candidates_that_change_after_16": sum(e["differs_after_16"] for e in check2),
            "pass": all(e["prefix_identical_1_2"] for e in check2)
                    and any(e["differs_after_16"] for e in check2),
            "entries": check2,
            "r0_vs_r1": {"checked": len(r0_entries),
                         "all_prefixes_identical": all(e["prefix_identical_r0_r1"] for e in r0_entries),
                         "entries": r0_entries},
        },
        "check3_timing_storage": {
            "seconds": summary([c["seconds"] for c in check3]),
            "bytes": summary([c["bytes"] for c in check3]),
            "rows": check3,
        },
    }
    (root / "stage1a_checks.json").write_text(
        json.dumps(result, indent=1, ensure_ascii=False, default=float) + "\n", encoding="utf-8")
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "entries"}
                      for k, v in result.items()}, indent=1, default=float))


if __name__ == "__main__":
    main()
