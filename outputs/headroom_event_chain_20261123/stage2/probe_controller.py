"""Stage 2 preparation: convert a commanded action delta into metres.

Section 6 requires the conversion to be read from the controller configuration,
not guessed.  This probes the robosuite OSC controller actually used in the
recorded runs:

  * the controller class and its `output_max` / `output_min`
  * the control frequency and the action scaling
  * a numeric check: push a small delta through the controller's own
    `set_goal` machinery and measure the resulting `goal_pos` change

Read-only; prints a JSON block to paste into the stage-2 protocol.
"""
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path("/home/duankaidi/expierence/WAMFailureRoutes")
sys.path.insert(0, str(REPO))


def main():
    import mujoco
    import controlled_runtime as runtime
    import stage1_context as C
    from controlled_common import normalize_source_row

    context = C.build_context()
    group = sorted(context["records"])[0]
    record = context["records"][group]
    source = normalize_source_row(record["source"])
    xml, initial, _ = runtime.source_xml(source, context)
    model = mujoco.MjModel.from_xml_string(xml)
    print("model timestep:", float(model.opt.timestep))

    from liberoplus.liberoplus.envs import OffScreenRenderEnv
    env = OffScreenRenderEnv(bddl_file_name=source["bddl_path"], camera_heights=64,
                             camera_widths=64, render_gpu_device_id=0)
    try:
        env.reset()
        robot = env.env.robots[0]
        controller = robot.controller
        info = {"controller_class": type(controller).__name__,
                "control_freq": float(env.env.control_freq),
                "model_timestep": float(model.opt.timestep),
                "controller_dt": 1.0 / float(env.env.control_freq)}
        for attr in ("output_max", "output_min", "input_max", "input_min",
                     "control_dim", "kp", "kd", "type"):
            if hasattr(controller, attr):
                value = getattr(controller, attr)
                info[attr] = (value.tolist() if isinstance(value, np.ndarray)
                              else value if isinstance(value, (int, float, str)) else str(type(value)))
        # how far does one unit of normalised translation command move the goal?
        base = np.zeros(controller.control_dim)
        controller.set_goal(base)
        start = np.asarray(controller.goal_pos).copy()
        delta = np.zeros(controller.control_dim)
        delta[0] = 0.1
        controller.set_goal(delta)
        moved = np.asarray(controller.goal_pos) - start
        info["goal_delta_for_0.1_x"] = moved.tolist()
        info["metres_per_action_unit_x"] = float(np.abs(moved[0]) / 0.1)
        # 16 steps of a constant command
        info["metres_over_16_steps_at_1.0"] = float(np.abs(moved[0]) / 0.1 * 16)
        info["note"] = ("action channel 0..2 are normalised translation in [-1,1]; "
                        "the value above is the goal displacement per unit command, "
                        "measured from the controller itself")
    finally:
        env.close()
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
