"""Stage 1a check 1: rerun ONE recorded block with the ORIGINAL r=0 seeds and
compare every physical field, step by step, against the stored trajectory.

The context / prefix / protocol hash come from the candidate HDF5 itself
(stage1_context.py), so this works regardless of which plan file produced it.

  python rerun_r0.py --out ROOT --states states.json --manifest C.json [--only-state S]
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = Path("/home/duankaidi/expierence/WAMFailureRoutes")
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(HERE))

import controlled_runtime as runtime  # noqa: E402
from controlled_common import dump  # noqa: E402
import stage1_context as C  # noqa: E402

FIELDS = ("sim_state", "proprio", "object_pose", "finger_contacts")


def digest(value):
    text = json.dumps(value, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode()).hexdigest()


def r0_seed(seed_base, group, decision_step, absolute_step):
    return int(digest([seed_base, group, [decision_step, absolute_step]])[:8], 16)


def first_difference(stored, fresh):
    n = min(len(stored["sim_state"]), len(fresh["sim_state"]))
    for index in range(n):
        for name in FIELDS:
            if not np.array_equal(stored[name][index], fresh[name][index]):
                return {"step": index, "field": name}
    if len(stored["sim_state"]) != len(fresh["sim_state"]):
        return {"step": n, "field": "length",
                "stored_len": len(stored["sim_state"]), "fresh_len": len(fresh["sim_state"])}
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--states", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--only-state", default=None)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    context = C.build_context()
    wanted = set(json.loads(Path(args.states).read_text()))
    if args.only_state:
        wanted &= {args.only_state}
    rows = [r for r in json.loads(Path(args.manifest).read_text()) if r["state_id"] in wanted]
    seed_base = context["plan"]["collection"]["protocol_seed"]

    policy = runtime.Policy(context)
    report = []
    try:
        for row in sorted(rows, key=lambda r: (r["state_id"], r["slot"])):
            record = context["records"][row["source_group"]]
            source = record["source"]
            step, slot = row["decision_step"], row["slot"]
            started = time.time()

            env, obs, _, _ = runtime.replay_start(context, source, record["prefix"], step)
            body, contacts = runtime.physical_mapping(env, runtime.target_body_name(source))
            trace = [runtime.capture(env, obs, body, contacts)]
            with np.load(Path(args.out) / "inputs" / (row["candidate_id"] + ".npz")) as handle:
                block = handle["executed_actions"]
            queue = list(block)
            limit = context["plan"]["collection"]["episode_limit"] - step
            for relative in range(limit):
                if not queue:
                    seed = r0_seed(seed_base, row["source_group"], step, step + relative)
                    queue = list(policy.actions(runtime.observation(obs),
                                                source["task"].replace("_", " "),
                                                seed)["executed_actions"])
                action = queue.pop(0)
                obs, _, _, _ = env.step(action.tolist())
                obs = runtime.refreshed_observation(env)
                trace.append(runtime.capture(env, obs, body, contacts))
                if bool(env.env.done):
                    break
            env.close()

            import h5py
            with h5py.File(row["raw"]["path"], "r") as handle:
                stored = {name: handle[f"truth/{name}"][:] for name in FIELDS}
            fresh = {name: np.stack([t[name] for t in trace]) for name in FIELDS}
            diff = first_difference(stored, fresh)
            report.append({"candidate_id": row["candidate_id"], "state_id": row["state_id"],
                           "slot": slot, "protocol_sha256": record["protocol_sha256"],
                           "steps_stored": len(stored["sim_state"]) - 1,
                           "steps_fresh": len(fresh["sim_state"]) - 1,
                           "exact": diff is None, "first_difference": diff,
                           "seconds": time.time() - started})
            print(json.dumps({k: report[-1][k] for k in
                              ("candidate_id", "exact", "first_difference", "seconds")}),
                  flush=True)
            if args.limit and len(report) >= args.limit:
                break
    finally:
        policy.close()
        dump(Path(args.out) / "stage1a_r0_reproduction.json",
             {"checked": len(report), "exact": sum(1 for r in report if r["exact"]),
              "candidates": report})
        print(json.dumps({"checked": len(report),
                          "exact": sum(1 for r in report if r["exact"])}))


if __name__ == "__main__":
    main()
