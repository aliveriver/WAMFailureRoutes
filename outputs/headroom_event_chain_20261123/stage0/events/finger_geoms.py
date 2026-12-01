import json
import sys
from pathlib import Path

import mujoco

REPO = Path("/home/duankaidi/expierence/WAMFailureRoutes")
sys.path.insert(0, str(REPO))

import controlled_runtime as runtime  # noqa: E402
from controlled_common import normalize_source_row  # noqa: E402

plan = json.loads(Path(sys.argv[1]).read_text())
root = Path(plan["paths"]["server_data_root"])
rows = json.loads((root / "manifests/sources.json").read_text())["rows"]
source = normalize_source_row(next(r for r in rows if r["source_group"] == sys.argv[2]))
xml, _, _ = runtime.source_xml(source, {"plan": plan})
model = mujoco.MjModel.from_xml_string(xml)
for geom in range(model.ngeom):
    name = model.geom(geom).name or ""
    if "finger" in name:
        print(geom, name, "body=", model.body(int(model.geom_bodyid[geom])).name)
print("---- gripper bodies ----")
for body in range(model.nbody):
    name = model.body(body).name or ""
    if "gripper" in name or "finger" in name:
        print(body, name)
