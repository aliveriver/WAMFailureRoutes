"""How far does a rerun with the ORIGINAL r=0 seeds drift from the stored trajectory?

Check 1 of stage 1a requires exact equality of every physical field.  This
script measures the actual divergence so the report can state it in real units
instead of only "not exact":

  * frame 0 (branch start): per-field max |difference|
  * frames 1..16 (the replayed block): same
  * after frame 16 (the continuation): same, plus whether the success label is
    unchanged

  python rerun_drift.py --out ROOT --states states.json --manifest C.json --limit 2
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import h5py
import numpy as np

HERE = Path(__file__).resolve().parent
REPO = Path("/home/duankaidi/expierence/WAMFailureRoutes")
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(HERE))

import controlled_runtime as runtime  # noqa: E402
from controlled_common import dump  # noqa: E402
import stage1_context as C  # noqa: E402

FIELDS = ("sim_state", "proprio", "object_pose")


def r0_seed(seed_base, group, decision_step, absolute_step):
    text = json.dumps([seed_base, group, [decision_step, absolute_step]],
                      sort_keys=True, separators=(",", ":"))
    return int(hashlib.sha256(text.encode()).hexdigest()[:8], 16)


def window_max(stored, fresh, name, lo, hi=None):
    a = stored[name][lo:hi]
    b = fresh[name][lo:hi]
    n = min(len(a), len(b))
    if n == 0:
        return None
    return float(np.abs(a[:n] - b[:n]).max())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--states", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--limit", type=int, default=2)
    args = parser.parse_args()

    context = C.build_context()
    wanted = set(json.loads(Path(args.states).read_text()))
    rows = [r for r in json.loads(Path(args.manifest).read_text()) if r["state_id"] in wanted]
    seed_base = context["plan"]["collection"]["protocol_seed"]
    policy = runtime.Policy(context)
    report = []
    try:
        for row in sorted(rows, key=lambda r: (r["state_id"], r["slot"]))[:args.limit]:
            record = context["records"][row["source_group"]]
            source = record["source"]
            step = row["decision_step"]
            started = time.time()
            env, obs, _, _ = runtime.replay_start(context, source, record["prefix"], step)
            body, contacts = runtime.physical_mapping(env, runtime.target_body_name(source))
            trace = [runtime.capture(env, obs, body, contacts)]
            with np.load(Path(args.out) / "inputs" / (row["candidate_id"] + ".npz")) as handle:
                block = handle["executed_actions"]
            queue = list(block)
            success = []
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
                success.append(bool(env.check_success()))
                trace.append(runtime.capture(env, obs, body, contacts))
                if bool(env.env.done):
                    break
            env.close()

            with h5py.File(row["raw"]["path"], "r") as handle:
                stored = {name: handle[f"truth/{name}"][:] for name in FIELDS}
                stored_contacts = handle["truth/finger_contacts"][:]
                stored_success = handle["truth/success"][:]
            fresh = {name: np.stack([t[name] for t in trace]) for name in FIELDS}
            fresh_contacts = np.stack([t["finger_contacts"] for t in trace])

            entry = {
                "candidate_id": row["candidate_id"], "slot": row["slot"],
                "decision_step": step, "steps_stored": len(stored["sim_state"]) - 1,
                "steps_fresh": len(fresh["sim_state"]) - 1,
                "frame0": {name: window_max(stored, fresh, name, 0, 1) for name in FIELDS},
                "block_1_16": {name: window_max(stored, fresh, name, 1, 17) for name in FIELDS},
                "after_16": {name: window_max(stored, fresh, name, 17, None) for name in FIELDS},
                "contact_frames_differing": int((stored_contacts[:len(fresh_contacts)] !=
                                                 fresh_contacts[:len(stored_contacts)]).any(axis=1).sum()),
                "stored_success": bool(stored_success.any()),
                "fresh_success": bool(any(success)),
                "stored_first_success": next((i + 1 for i, v in enumerate(stored_success) if v), None),
                "fresh_first_success": next((i + 1 for i, v in enumerate(success) if v), None),
                "seconds": time.time() - started,
            }
            report.append(entry)
            print(json.dumps(entry, default=float), flush=True)
    finally:
        policy.close()
        dump(Path(args.out) / "stage1a_r0_drift.json", {"candidates": report})


if __name__ == "__main__":
    main()
