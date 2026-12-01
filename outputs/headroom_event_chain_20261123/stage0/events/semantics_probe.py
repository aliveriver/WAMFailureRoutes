"""Read-only field-semantics probe for the LIBERO-Spatial HDF5 contract.

Run on the server with the simulation interpreter:
  /home/duankaidi/LIBERO-plus/.venv/bin/python semantics_probe.py <plan.json> <source_group> <candidate.hdf5>
"""
import json
import sys
from pathlib import Path

import h5py
import mujoco
import numpy as np

REPO = Path("/home/duankaidi/expierence/WAMFailureRoutes")
sys.path.insert(0, str(REPO))

import controlled_runtime as runtime  # noqa: E402
from controlled_common import normalize_source_row, target_body_name  # noqa: E402


def load_source(root, group):
    rows = json.loads((root / "manifests/sources.json").read_text())["rows"]
    for row in rows:
        if row["source_group"] == group:
            return normalize_source_row(row)
    raise SystemExit(f"source group {group} not found")


def describe_model(model, data, body_name):
    body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
    print(f"target_body={body_name} body_id={body}")
    print(f"nq={model.nq} nbody={model.nbody} ngeom={model.ngeom}")
    children = {body}
    for child in range(model.nbody):
        parent = child
        while parent > 0:
            if parent == body:
                children.add(child)
                break
            parent = int(model.body_parentid[parent])
    print("subtree_bodies=", [model.body(i).name for i in sorted(children)])
    print("body_xpos=", np.round(data.xpos[body], 6).tolist())
    zs, names = [], []
    for geom in range(model.ngeom):
        if int(model.geom_bodyid[geom]) in children:
            names.append(model.geom(geom).name)
            zs.append((float(data.geom_xpos[geom][2]), float(model.geom_rbound[geom])))
    print("object_geoms=", names)
    print("geom_world_z_and_rbound=", [(round(z, 5), round(r, 5)) for z, r in zs])
    if zs:
        zmin = min(z - r for z, r in zs)
        zmax = max(z + r for z, r in zs)
        centre = (zmin + zmax) / 2
        print(f"aabb_z=[{zmin:.5f},{zmax:.5f}] centre={centre:.5f} "
              f"body_origin_minus_aabb_centre={data.xpos[body][2] - centre:+.5f}")
    fingers = {}
    for name in ("finger1_collision", "finger1_pad_collision",
                 "finger2_collision", "finger2_pad_collision"):
        gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
        fingers[name] = gid
        print(f"finger_geom {name} id={gid} body={model.body(int(model.geom_bodyid[gid])).name if gid >= 0 else None}")
    return body, children, fingers


def phase_table(path):
    with h5py.File(path, "r") as handle:
        actions = handle["actions/full_executed"][:]
        contacts = handle["truth/finger_contacts"][:]
        pose = handle["truth/object_pose"][:]
        proprio = handle["truth/proprio"][:]
        meta = json.loads(handle.attrs["metadata"])
    command = actions[:, 6]
    closed = np.where(command > 0.5)[0]
    opened_again = np.where((command < -0.5) & (np.arange(len(command)) > (closed[0] if len(closed) else 0)))[0]
    print(f"steps={len(command)} decision_step={meta['decision_step']} "
          f"termination={meta['termination']} first_close_step={int(closed[0]) + 1 if len(closed) else None} "
          f"reopen_step={int(opened_again[0]) + 1 if len(opened_again) else None}")
    zero = pose[0, 2]
    rows = []
    marks = [0]
    if len(closed):
        marks += [int(closed[0]) - 2, int(closed[0]), int(closed[0]) + 2]
    if len(opened_again):
        marks += [int(opened_again[0]) - 2, int(opened_again[0]), int(opened_again[0]) + 2]
    marks += list(range(0, len(command), 20))
    for step in sorted({m for m in marks if 0 <= m < len(command)}):
        rows.append((step + 1, float(command[step]), float(proprio[step + 1, 0]),
                     float(proprio[step + 1, 1]), bool(contacts[step + 1, 0]),
                     bool(contacts[step + 1, 1]), float(pose[step + 1, 2] - zero)))
    print("step cmd qpos0 qpos1 contactL contactR dz")
    for row in rows:
        print(f"{row[0]:4d} {row[1]:+.3f} {row[2]:+.4f} {row[3]:+.4f} {int(row[4])} {int(row[5])} {row[6]:+.4f}")
    print("gripper_qpos_range=", float(proprio[:, 0].min()), float(proprio[:, 0].max()))


def main(plan_path, group, candidate_path):
    plan = json.loads(Path(plan_path).read_text())
    root = Path(plan["paths"]["server_data_root"])
    source = load_source(root, group)
    xml, initial, mappings = runtime.source_xml(source, {"plan": plan})
    print(f"resolved_xml_chars={len(xml)} assets_remapped={len(mappings)}")
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    prefixes = sorted((root / "manifests/prefixes").glob(f"*/{group}.npz"))
    print("prefix_candidates=", [str(p) for p in prefixes])
    prefix = prefixes[-1]
    with np.load(prefix) as handle:
        state = handle["sim_states"][0]
        print("prefix_actions_shape=", handle["actions"].shape)
    print("source_initial_state_shape=", np.asarray(initial).shape, "prefix_state_shape=", state.shape)
    data.qpos[:] = state[1:1 + model.nq]
    data.qvel[:] = state[1 + model.nq:1 + model.nq + model.nv]
    mujoco.mj_forward(model, data)
    print("header_time=", state[0])
    describe_model(model, data, target_body_name(source))
    phase_table(candidate_path)


if __name__ == "__main__":
    main(*sys.argv[1:4])
