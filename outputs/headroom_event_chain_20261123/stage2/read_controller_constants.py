"""Read the OSC controller's scaling constants without rendering.

The stage-2 offset needs metres-per-action-unit.  `probe_controller.py` measures
it inside a live environment, which needs EGL; this script reads the same
constants from the controller source instead, so the conversion can be
documented even while every GPU is busy.

Read-only.
"""
import inspect
import json

import numpy as np

from robosuite.controllers import controller_factory


def describe(cls):
    out = {"class": cls.__name__, "module": cls.__module__}
    try:
        source = inspect.getsource(cls)
    except OSError:
        return out
    for line in source.splitlines():
        text = line.strip()
        for key in ("output_max", "output_min", "input_max", "input_min",
                    "control_dim", "kp", "kd", "ramp_ratio", "uncouple_pos_ori"):
            if text.startswith(key) or f"self.{key}" in text:
                out.setdefault("lines", []).append(text[:160])
    return out


def main():
    result = {}
    for name in ("OSC_POSE", "OSC_POSITION", "JOINT_POSITION"):
        try:
            cls = controller_factory(name=name)
        except Exception as error:                       # noqa: BLE001
            result[name] = {"error": repr(error)}
            continue
        result[name] = describe(cls)

    # the config actually used by the recorded runs
    import liberoplus
    from pathlib import Path
    root = Path(liberoplus.__file__).parent
    configs = list(root.rglob("config*.json")) + list(root.rglob("controller*.json"))
    result["liberoplus_config_files"] = [str(p) for p in configs[:10]]
    for path in configs[:10]:
        try:
            text = path.read_text()
        except OSError:
            continue
        if "OSC_POSE" in text:
            result.setdefault("configs_with_OSC_POSE", []).append(
                {"path": str(path), "snippet": text[:600]})
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
