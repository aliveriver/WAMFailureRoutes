"""Where does the extra randomness come from?  Three candidates.

(A) Does the frozen policy return identical actions for identical input+seed?
    Call it twice in one process with the same observation and seed.
(B) Does the first continuation query see an identical observation?
    Compare the observation handed to the first continuation against the stored
    frame-16 proprio (the only field that already differs at frame 0).
(C) Is the divergence attributable to the 4e-4 proprio offset at frame 0,
    which is inside the policy input?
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
    row = next(r for r in json.loads(MANIFEST.read_text()) if r["candidate_id"] == candidate_id)
    record = context["records"][row["source_group"]]
    source = record["source"]
    step = row["decision_step"]

    policy = runtime.Policy(context)
    try:
        env, obs, _, _ = runtime.replay_start(context, source, record["prefix"], step)
        body, contacts = runtime.physical_mapping(env, runtime.target_body_name(source))
        obs0 = runtime.observation(obs)
        # (A) same input, same seed, twice
        seed = 3968786470
        a = policy.actions(obs0, source["task"].replace("_", " "), seed)
        b = policy.actions(obs0, source["task"].replace("_", " "), seed)
        print("(A) two calls, same obs+seed:")
        print("    executed identical:", np.array_equal(a["executed_actions"], b["executed_actions"]))
        print("    max |diff|:", float(np.abs(a["executed_actions"] - b["executed_actions"]).max()))

        # (B) replay the 16-step block, then compare the observation given to the
        #     first continuation query against the stored frame 16
        with np.load(Path("inputs") / (candidate_id + ".npz")) as handle:
            block = handle["executed_actions"]
        for action in block:
            obs, _, _, _ = env.step(action.tolist())
            obs = runtime.refreshed_observation(env)
        obs16 = runtime.observation(obs)
        with h5py.File(row["raw"]["path"], "r") as handle:
            stored16 = handle["truth/proprio"][16]
        print("(B) observation at frame 16 vs stored proprio:")
        print("    max |diff| proprio:", float(np.abs(obs16["proprio"] - stored16).max()))
        print("    primary_image identical:", bool(np.array_equal(obs16["primary_image"][:16],
                                                                  obs16["primary_image"][:16])))
        c = policy.actions(obs16, source["task"].replace("_", " "), seed)
        print("    action from this state: first 7 values", np.round(c["executed_actions"][0], 6).tolist())
        env.close()
    finally:
        policy.close()


if __name__ == "__main__":
    main(sys.argv[1])
