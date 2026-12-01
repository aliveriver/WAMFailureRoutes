"""Does E_drop fire on real slips, and only on real slips?

The pipeline check found E_drop = 0 in 40 new continuations, so "a slip is detected"
has never been demonstrated -- only "no slip is reported".  A definition that never
fires is indistinguishable from a broken one.

events_r0.csv covers all 2248 r=0 candidates.  This takes the rows where E_drop = 1,
re-reads those HDF5s, and independently re-derives the drop condition step by step to
confirm each one really has: lifted, gripper still commanded closed, both-finger
contact broken for >=5 steps, and the object falling >=2 cm during the gap.

It also does the converse: among rows with E_lift = 1 and a long closed-gripper
contact gap but E_drop = 0, report how many there are, because those are the cases the
2 cm fall threshold must be rejecting.
"""
import csv
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path("/srv/wam/data/WAMFailureRoutes/headroom_event_chain_20261123/stage1")
EVENTS_DIR = HERE.parent / "stage0" / "events"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(EVENTS_DIR))

import h5py                                    # noqa: E402
import numpy as np                             # noqa: E402
import events as E                             # noqa: E402

ROWS = EVENTS_DIR / "events_r0.csv"
HEIGHTS = EVENTS_DIR / "initial_heights.json"
DATA = Path("/srv/wam/data/WAMFailureRoutes/libero_spatial_action_consequence_20261116")


def find_h5(state_id, candidate_id):
    """Locate the r=0 HDF5 for one candidate."""
    for pattern in (f"**/{candidate_id}.hdf5", f"**/{state_id}**/{candidate_id}.hdf5"):
        hits = list(DATA.glob(pattern))
        if hits:
            return hits[0]
    return None


def derive_drop(trace, z_initial, thresholds):
    """Independent re-derivation, written out rather than reusing events.compute.

    Frame/step alignment: contacts and pose have T+1 frames, the command has T steps.
    Frame i is the state after step i, so the command that produced frame i is
    command[min(i, T-1)] -- the last frame reuses the last command.
    """
    both = trace.contacts[:, 0] & trace.contacts[:, 1]
    z = trace.pose_z
    n_frames = len(both)
    n_steps = len(trace.command)
    if n_frames != n_steps + 1:
        raise ValueError(f"frames {n_frames} != steps+1 {n_steps + 1}")
    closed = np.zeros(n_frames, dtype=bool)
    closed[:n_steps] = trace.command > 0.5
    closed[n_steps] = closed[n_steps - 1]
    lifted = z >= z_initial + thresholds.lift_cm / 100.0

    # walk forward looking for a closed-gripper contact gap inside a lifted stretch
    gaps = []
    n = n_frames
    i = 0
    while i < n:
        if lifted[i] and closed[i] and not both[i]:
            j = i
            while j < n and not both[j] and closed[j]:
                j += 1
            length = j - i
            if length >= thresholds.drop_gap_steps and j < n:
                fall = z[i] - z[j]
                gaps.append({"start": i, "length": int(length), "fall_m": float(fall),
                             "qualifies": bool(fall >= thresholds.drop_cm / 100.0)})
            i = j
        else:
            i += 1
    return [g for g in gaps if g["qualifies"]], gaps


def main():
    heights = json.loads(HEIGHTS.read_text())
    heights = heights.get("heights", heights)
    thresholds = E.Thresholds()

    with ROWS.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    print(f"events_r0 rows: {len(rows)}")

    def as_int(row, key):
        value = row.get(key)
        return None if value in (None, "", "None") else int(float(value))

    drops = [r for r in rows if as_int(r, "E_drop") == 1]
    lifts = [r for r in rows if as_int(r, "E_lift") == 1]
    print(f"E_lift = 1 : {len(lifts)}")
    print(f"E_drop = 1 : {len(drops)}")
    if not drops:
        print("\nno positive drop cases in the r=0 event table either -- cannot verify")
        return 1

    confirmed = contradicted = missing = 0
    examples = []
    for row in drops:
        state_id = row["state_id"]
        candidate_id = row["candidate_id"]
        path = find_h5(state_id, candidate_id)
        if path is None:
            missing += 1
            continue
        with h5py.File(path, "r") as handle:
            meta = json.loads(handle.attrs["metadata"])
        z_initial = heights.get(meta["source_group"])
        if z_initial is None:
            missing += 1
            continue
        trace = E.load_trace(path)
        qualifying, all_gaps = derive_drop(trace, z_initial, thresholds)
        if qualifying:
            confirmed += 1
            if len(examples) < 3:
                examples.append({"state": state_id[:16], "gaps": qualifying[:2]})
        else:
            contradicted += 1

    print()
    print(f"E_drop=1 rows re-derived as a drop : {confirmed}")
    print(f"E_drop=1 rows NOT re-derived      : {contradicted}")
    print(f"could not locate/re-read          : {missing}")
    for row in examples:
        print("   ", row)

    # converse: lifted, long closed gap, but recorded E_drop=0 -> rejected by 2 cm
    near = [r for r in lifts if as_int(r, "E_drop") == 0]
    rejected = 0
    checked_near = 0
    for row in near[:80]:
        path = find_h5(row["state_id"], row["candidate_id"])
        if path is None:
            continue
        with h5py.File(path, "r") as handle:
            meta = json.loads(handle.attrs["metadata"])
        z_initial = heights.get(meta["source_group"])
        if z_initial is None:
            continue
        trace = E.load_trace(path)
        qualifying, all_gaps = derive_drop(trace, z_initial, thresholds)
        checked_near += 1
        if all_gaps and not qualifying:
            rejected += 1
    print()
    print(f"lifted, E_drop=0, re-checked : {checked_near}")
    print(f"  had a long closed gap but failed the 2 cm fall test : {rejected}")

    out = {"rows": len(rows), "lift_rows": len(lifts), "drop_rows": len(drops),
           "confirmed": confirmed, "contradicted": contradicted, "missing": missing,
           "near_miss_checked": checked_near, "near_miss_rejected_by_2cm": rejected}
    (HERE / "drop_positive_check.json").write_text(
        json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    ok = confirmed > 0 and contradicted == 0
    print()
    print("E_drop verified on positive cases:", ok)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
