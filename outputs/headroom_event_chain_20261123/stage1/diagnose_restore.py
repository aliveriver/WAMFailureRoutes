"""Compare the branch-start state of a fresh restore against the stored r=0 frame 0.

Separates three cases:
  (a) sim_state identical, proprio differs   -> observation path differs
  (b) sim_state differs                      -> restoration differs
  (c) both identical but later frames diverge -> continuation seed / policy
"""
import json
import sys
from pathlib import Path

import h5py
import numpy as np

HERE = Path(__file__).resolve().parent
REPO = Path("/home/duankaidi/expierence/WAMFailureRoutes")
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(HERE))

import controlled_runtime as runtime  # noqa: E402
import stage1_context as C  # noqa: E402

MANIFEST = HERE.parent / "stage0/candidates.json"


def main(candidate_id):
    context = C.build_context()
    index = json.loads(MANIFEST.read_text())
    row = next(r for r in index if r["candidate_id"] == candidate_id)
    record = context["records"][row["source_group"]]
    source = record["source"]
    step = row["decision_step"]

    env, obs, prefix_actions, provenance = runtime.replay_start(
        context, source, record["prefix"], step)
    body, contacts = runtime.physical_mapping(env, runtime.target_body_name(source))
    fresh = runtime.capture(env, obs, body, contacts)
    env.close()

    with h5py.File(row["raw"]["path"], "r") as handle:
        stored_pose = handle["truth/object_pose"][0]
        stored_prop = handle["truth/proprio"][0]
        stored_state = handle["truth/sim_state"][0]
        stored_contacts = handle["truth/finger_contacts"][0]
        stored_controller = handle["truth/controller_json"][0]
        meta = json.loads(handle.attrs["metadata"])

    print("decision_step", step, "prefix actions", len(prefix_actions))
    print("sim_state equal:", np.array_equal(stored_state, fresh["sim_state"]),
          "max abs diff:", float(np.abs(stored_state - fresh["sim_state"]).max()))
    print("proprio equal:", np.array_equal(stored_prop, fresh["proprio"]))
    print("  stored:", np.round(stored_prop, 9).tolist())
    print("  fresh :", np.round(fresh["proprio"], 9).tolist())
    print("  diff  :", np.round(stored_prop - fresh["proprio"], 9).tolist())
    print("object_pose equal:", np.array_equal(stored_pose, fresh["object_pose"]))
    print("contacts equal:", np.array_equal(stored_contacts, fresh["finger_contacts"]),
          stored_contacts.tolist(), fresh["finger_contacts"].tolist())
    print("controller equal:", stored_controller == fresh["controller_json"])
    print("metadata restoration:", meta.get("restoration"))
    print("metadata actual_branch_state_sha256:", meta.get("actual_branch_state_sha256"))
    import hashlib
    print("fresh sim_state sha256:", hashlib.sha256(fresh["sim_state"].tobytes()).hexdigest())


if __name__ == "__main__":
    main(sys.argv[1])
