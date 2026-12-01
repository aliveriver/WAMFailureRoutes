"""Is the repeated-continuation path deterministic run to run?

Runs the same candidate twice in two fresh environments with the same r=0 seed
and compares (a) frame 0, (b) the replayed block, (c) the whole continuation.

If the two fresh runs agree exactly but both differ from the stored r=0 file,
the offset is a property of the ORIGINAL collection (different code identity),
not nondeterminism in this stage -- which is what stage 1a check 1 asks about.
If the two fresh runs disagree, the pipeline itself is nondeterministic and
stage 1 is blocked (§5.4 check 2).

  python determinism_check.py candidate_id
"""
import hashlib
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
FIELDS = ("sim_state", "proprio", "object_pose", "finger_contacts")


def r0_seed(seed_base, group, step, absolute):
    text = json.dumps([seed_base, group, [step, absolute]], sort_keys=True, separators=(",", ":"))
    return int(hashlib.sha256(text.encode()).hexdigest()[:8], 16)


def run_once(context, policy, row, record):
    source = record["source"]
    step = row["decision_step"]
    seed_base = context["plan"]["collection"]["protocol_seed"]
    env, obs, _, _ = runtime.replay_start(context, source, record["prefix"], step)
    body, contacts = runtime.physical_mapping(env, runtime.target_body_name(source))
    trace = [runtime.capture(env, obs, body, contacts)]
    with np.load(HERE / "inputs" / (row["candidate_id"] + ".npz")) as handle:
        block = handle["executed_actions"]
    queue = list(block)
    success = []
    for relative in range(context["plan"]["collection"]["episode_limit"] - step):
        if not queue:
            queue = list(policy.actions(runtime.observation(obs),
                                        source["task"].replace("_", " "),
                                        r0_seed(seed_base, row["source_group"], step,
                                                step + relative))["executed_actions"])
        obs, _, _, _ = env.step(queue.pop(0).tolist())
        obs = runtime.refreshed_observation(env)
        success.append(bool(env.check_success()))
        trace.append(runtime.capture(env, obs, body, contacts))
        if bool(env.env.done):
            break
    env.close()
    return {name: np.stack([t[name] for t in trace]) for name in FIELDS}, np.asarray(success), trace


def maxdiff(a, b, name):
    n = min(len(a[name]), len(b[name]))
    if not n:
        return None
    x, y = a[name][:n], b[name][:n]
    if x.dtype == bool:
        return float(np.mean(x != y))
    return float(np.abs(x - y).max())


def main(candidate_id):
    context = C.build_context()
    row = next(r for r in json.loads(MANIFEST.read_text()) if r["candidate_id"] == candidate_id)
    record = context["records"][row["source_group"]]
    policy = runtime.Policy(context)
    try:
        first, succ1, trace1 = run_once(context, policy, row, record)
        second, succ2, trace2 = run_once(context, policy, row, record)
    finally:
        policy.close()

    with h5py.File(row["raw"]["path"], "r") as handle:
        stored = {name: handle[f"truth/{name}"][:] for name in FIELDS}

    print("candidate", candidate_id, "decision_step", row["decision_step"])
    print("run1 vs run2 (fresh, same seed):")
    for name in FIELDS:
        print(f"  {name}: max|diff| = {maxdiff(first, second, name)}")
    print("  success run1/run2:", bool(succ1.any()), bool(succ2.any()),
          "len", len(succ1), len(succ2))
    print("  identical traces:", all(maxdiff(first, second, n) == 0 for n in FIELDS)
          and len(succ1) == len(succ2) and np.array_equal(succ1, succ2))
    print("run1 vs STORED r=0:")
    for name in FIELDS:
        print(f"  {name}: max|diff| = {maxdiff(first, stored, name)}")
    with h5py.File(row["raw"]["path"], "r") as handle:
        stored_success = handle["truth/success"][:]
    print("  stored success:", bool(stored_success.any()),
          "fresh run1 success:", bool(succ1.any()))


if __name__ == "__main__":
    main(sys.argv[1])
