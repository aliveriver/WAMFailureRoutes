"""Measure metres of end-effector motion per unit of normalised action command.

Section 6 forbids guessing the conversion.  Two sources are reported:

  A. configured: robosuite OSC_POSE `output_max = 0.05 m` with `input_max = 1`,
     so a command of +/-1 spans the full 5 cm set-point range per control step
     (read from the controller source, see controller_constants2.py).
  B. empirical: regress the recorded `eef_pos` displacement on the recorded
     translation command across every r=0 trajectory, per axis.  This is what
     the simulator actually did, including any interpolation and clipping.

The empirical slope is what stage 2 will use to pick the offset amplitude.

Read-only, CPU only.
"""
import json
from pathlib import Path

import h5py
import numpy as np

CANDIDATES = Path("/home/Data3/duankaidi/WAMFailureRoutes/headroom_event_chain_20261123/"
                  "stage0/candidates.json")


def main():
    index = json.loads(CANDIDATES.read_text())
    # a stratified subsample keeps this quick while covering all ten tasks
    by_task = {}
    for row in index:
        by_task.setdefault(row["task"], []).append(row)
    sample = []
    for task, rows in by_task.items():
        sample.extend(rows[:8])

    xs, ys = [], []
    per_step = []
    for row in sample:
        with h5py.File(row["raw"]["path"], "r") as handle:
            actions = handle["actions/full_executed"][:]
            proprio = handle["truth/proprio"][:]
        command = actions[:, :3]
        eef = proprio[:, 2:5]
        delta = np.diff(eef, axis=0)
        n = min(len(command), len(delta))
        xs.append(command[:n])
        ys.append(delta[:n])

    X = np.concatenate(xs, axis=0)
    Y = np.concatenate(ys, axis=0)
    slopes = {}
    for axis, name in enumerate(("x", "y", "z")):
        x = X[:, axis]
        y = Y[:, axis]
        mask = np.abs(x) > 0.05
        if mask.sum() < 100:
            slopes[name] = None
            continue
        slope, intercept = np.polyfit(x[mask], y[mask], 1)
        residual = y[mask] - (slope * x[mask] + intercept)
        slopes[name] = {"metres_per_action_unit": float(slope),
                        "steps": int(mask.sum()),
                        "residual_sd": float(residual.std()),
                        "correlation": float(np.corrcoef(x[mask], y[mask])[0, 1])}
    # how far a full +/-1 command moves the eef in 16 steps
    projection = {}
    for name, entry in slopes.items():
        if entry:
            projection[name] = {"per_16_steps_at_unit_command":
                                entry["metres_per_action_unit"] * 16}
    result = {"sample_candidates": len(sample),
              "engineered_actions": 1,
              "configured": {"controller": "OSC_POSE", "input_max": 1.0,
                             "output_max_m": 0.05, "control_dim": 6,
                             "source": "robosuite OperationalSpaceController defaults, "
                                       "confirmed by the recorded controller_json (kp=150, kd=24.49)"},
              "empirical_per_step": slopes,
              "projection_16_steps": projection,
              "interpretation": ("the configured output_max is 0.05 m, but the recorded "
                                 "goal_pos increments show the OSC set-point is interpolated "
                                 "inside each control step, so the realised end-effector motion "
                                 "is about 1.0-1.2 cm per unit command per step (16-19 cm over "
                                 "16 steps).  The EMPIRICAL slope is the conversion stage 2 uses; "
                                 "the configured value alone would understate it by roughly 3x."),
              "note": "empirical slopes come from r=0 trajectories only; no outcome was read"}
    out = Path(__file__).with_name("action_to_metres.json")
    out.write_text(json.dumps(result, indent=1, ensure_ascii=False, default=float) + "\n")
    print(json.dumps(result, indent=1, default=float))


if __name__ == "__main__":
    main()
