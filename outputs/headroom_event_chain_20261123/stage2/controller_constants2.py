"""Find the OSC scaling constants actually used by the recorded runs.

Two independent sources:
  1. the controller source file (output_max / input_max / control_dim);
  2. the per-step `truth/controller_json` recorded inside a candidate HDF5,
     which stores the live controller's `kp`, `kd`, `goal_pos`, `control_dim`
     for every step.  The goal_pos series across a step shows how far one unit
     of command moves the target, which is the metres-per-unit we need.

Read-only.
"""
import json
from pathlib import Path

import h5py
import numpy as np

REPO = Path("/home/duankaidi/expierence/WAMFailureRoutes")
CANDIDATES = Path("/home/Data3/duankaidi/WAMFailureRoutes/headroom_event_chain_20261123/"
                  "stage0/candidates.json")


def source_constants():
    import inspect
    from robosuite.controllers import osc
    out = {}
    for name in ("OperationalSpaceController", "OSC"):
        cls = getattr(osc, name, None)
        if cls is None:
            continue
        src = inspect.getsource(cls)
        out[name] = [line.strip() for line in src.splitlines()
                     if any(key in line for key in
                            ("output_max", "output_min", "input_max", "input_min",
                             "control_dim", "self.kp", "self.kd", "ramp_ratio"))][:20]
    return out


def recorded_controller():
    index = json.loads(CANDIDATES.read_text())
    row = index[0]
    with h5py.File(row["raw"]["path"], "r") as handle:
        raw = handle["truth/controller_json"][:]
        actions = handle["actions/full_executed"][:]
    entries = [json.loads(item) for item in raw[:5]]
    kp = entries[0].get("kp")
    kd = entries[0].get("kd")
    control_dim = entries[0].get("control_dim")
    goals = []
    for entry in entries:
        goal = entry.get("goal_pos")
        if isinstance(goal, dict) and "values" in goal:
            goals.append(np.asarray(goal["values"], dtype=float))
    steps = []
    for i in range(1, min(len(goals), 6)):
        steps.append({"step": i, "delta_goal": (goals[i] - goals[i - 1]).tolist(),
                      "command": actions[i - 1].tolist()})
    return {"kp": kp, "kd": kd, "control_dim": control_dim,
            "goal_series": [[float(v) for v in g] for g in goals],
            "deltas": steps,
            "note": "goal_pos is the OSC set-point; its increment per step is the "
                    "position gain applied to the normalised command"}


if __name__ == "__main__":
    print(json.dumps({"source_constants": source_constants(),
                      "recorded": recorded_controller()}, indent=1))
