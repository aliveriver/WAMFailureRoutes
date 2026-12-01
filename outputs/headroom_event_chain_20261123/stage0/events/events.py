"""Physical event extraction for one recorded LIBERO-Spatial branch trajectory.

Reads only physical fields (actions/full_executed, truth/finger_contacts,
truth/object_pose, truth/proprio).  Success labels are deliberately not read
here so that the threshold-setting pass stays blind.

Event definitions follow the pre-registered table in the goal; thresholds are
parameters so that the blind pass can freeze them before labels are joined.
"""
import json
from dataclasses import dataclass, field

import h5py
import numpy as np


@dataclass
class Thresholds:
    contact_steps: int = 3
    lift_cm: float = 3.0
    drop_gap_steps: int = 5
    drop_cm: float = 2.0


def runs(mask):
    """Return (start, length) for each maximal True run (frame indices)."""
    result = []
    start = None
    for index, value in enumerate(mask):
        if value and start is None:
            start = index
        elif not value and start is not None:
            result.append((start, index - start))
            start = None
    if start is not None:
        result.append((start, len(mask) - start))
    return result


@dataclass
class Trace:
    contacts: np.ndarray
    pose_z: np.ndarray
    command: np.ndarray
    extra: dict = field(default_factory=dict)


def load_trace(path):
    with h5py.File(path, "r") as handle:
        actions = handle["actions/full_executed"][:]
        contacts = handle["truth/finger_contacts"][:].astype(bool)
        pose = handle["truth/object_pose"][:]
        meta = json.loads(handle.attrs["metadata"])
    if contacts.shape[0] != len(actions) + 1:
        raise ValueError(f"{path}: contact frames {contacts.shape[0]} != steps+1 {len(actions) + 1}")
    if len(actions) != meta["steps"]:
        raise ValueError(f"{path}: steps {len(actions)} != metadata {meta['steps']}")
    return Trace(contacts=contacts, pose_z=pose[:, 2].copy(), command=actions[:, 6].copy(),
                 extra={"decision_step": meta["decision_step"], "steps": len(actions),
                        "termination": meta["termination"], "metadata": meta})


def compute(trace, z_initial, thresholds=Thresholds()):
    both = trace.contacts[:, 0] & trace.contacts[:, 1]
    z = trace.pose_z
    z0 = z_initial
    lift_mask = z >= z0 + thresholds.lift_cm / 100.0
    contact_runs = runs(both)
    lift_runs = runs(lift_mask)

    longest_contact = max((length for _, length in contact_runs), default=0)
    longest_lift = max((length for _, length in lift_runs), default=0)
    best_contact = max(contact_runs, key=lambda item: item[1], default=None)
    best_lift = max(lift_runs, key=lambda item: item[1], default=None)

    e_contact = int(longest_contact >= thresholds.contact_steps)
    e_lift = int(longest_lift >= thresholds.contact_steps)
    e_hold = int(longest_contact)

    def onset(run):
        return None if run is None else int(run[0])

    # Closed-gripper contact gaps inside a lifted period: candidate slips.
    gaps = []
    closed = trace.command > 0.5
    in_gap = False
    for frame in range(1, len(both)):
        lifted_here = bool(lift_mask[frame])
        gap_here = lifted_here and not both[frame] and closed[frame - 1]
        if gap_here and not in_gap:
            gap_start = frame
            in_gap = True
        if in_gap and (not gap_here or frame == len(both) - 1):
            gap_end = frame if not gap_here else frame + 1
            length = gap_end - gap_start
            drop = float(z[gap_start:gap_end].max() - z[gap_start:gap_end].min()) if length else 0.0
            gaps.append({"start": int(gap_start), "length": int(length), "drop_m": drop})
            in_gap = False

    qualifying = [g for g in gaps if g["length"] >= thresholds.drop_gap_steps
                  and g["drop_m"] >= thresholds.drop_cm / 100.0]
    e_drop = int(bool(qualifying))
    drop_onset = min((g["start"] for g in qualifying), default=None)

    record = {
        "start_contact": int(bool(both[0])),
        "start_lifted": int(bool(lift_mask[0])),
        "remaining_horizon": int(220 - trace.extra["decision_step"]),
        "steps": int(trace.extra["steps"]),
        "termination": trace.extra["termination"],
        "z_initial": float(z0),
        "z_start": float(z[0]),
        "max_z_above_initial_m": float(z.max() - z0),
        "longest_contact_run": int(longest_contact),
        "n_contact_runs": len(contact_runs),
        "longest_lift_run": int(longest_lift),
        "n_lift_runs": len(lift_runs),
        "max_closed_gap": int(max((g["length"] for g in gaps), default=0)),
        "max_closed_gap_drop_m": float(max((g["drop_m"] for g in gaps), default=0.0)),
        "closed_gaps": ";".join(f"{g['start']}:{g['length']}:{g['drop_m']:.4f}" for g in gaps[:12]),
        # frozen-threshold events
        "E_contact": e_contact,
        "E_contact_onset": onset(best_contact if e_contact else None),
        "E_lift": e_lift,
        "E_lift_onset": onset(best_lift if e_lift else None),
        "E_hold": e_hold,
        "E_hold_onset": onset(best_contact),
        "E_drop": e_drop,
        "E_drop_onset": drop_onset,
    }
    for name in ("E_contact", "E_lift", "E_hold", "E_drop"):
        value = record[name + "_onset"]
        record["in_block_" + name] = int(value is not None and value <= 16)
        if record[name + "_onset"] is None:
            record["in_block_" + name] = 0
    return record


def first_success(trace):
    """Success timing is joined only after thresholds freeze."""
    meta = trace.extra["metadata"]
    return meta.get("first_success_absolute_step")
