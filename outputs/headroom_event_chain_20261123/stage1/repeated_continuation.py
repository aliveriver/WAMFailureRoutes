"""Repeated continuations of already-recorded candidate blocks (stage 1a/1b/1).

Per (state, slot, r):
  1. restore the branch state with the frozen, already-verified procedure
     (fresh environment + exact prefix replay),
  2. replay the candidate's recorded 16-step executed actions verbatim,
  3. continue with the frozen policy and a NEW seed
     int(digest([20261116, source_group, [decision_step, absolute_step, "rep", r]])[:8], 16),
  4. never truncate on success, run to 220 - decision_step,
  5. write every physical field per step, default image frames only.

The r=0 protocol hash, prefix record and proposal seed are taken from the
candidate HDF5 itself, so the storage key matches the recorded candidate and no
assumption about which plan file was used is needed.

Usage (server, simulation interpreter):
  python repeated_continuation.py --out ROOT --states states.json --r 1 \
      [--limit N] [--only-state STATE]
"""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = Path("/home/duankaidi/expierence/WAMFailureRoutes")
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(HERE))

import controlled_runtime as runtime  # noqa: E402
from controlled_common import dump, read, sha  # noqa: E402
from controlled_contracts import candidate_key  # noqa: E402
import stage1_context as C  # noqa: E402

STORAGE_CAP_GIB = 256.0
FREE_RESERVE_GIB = 30.0


def digest(value):
    text = json.dumps(value, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode()).hexdigest()


def new_seed(seed_base, group, decision_step, absolute_step, repetition):
    return int(digest([seed_base, group, [decision_step, absolute_step, "rep", repetition]])[:8], 16)


def repeated_key(protocol_sha, task, group, step, slot, seed, repetition):
    return candidate_key(protocol_sha, task, group, step, slot, seed) + f"_rep{repetition}"


def used_bytes(roots):
    seen, size = set(), 0
    for root in roots:
        for directory, _, names in os.walk(root, followlinks=False):
            for name in names:
                path = Path(directory) / name
                if path.is_symlink():
                    continue
                stat = path.stat()
                key = (stat.st_dev, stat.st_ino)
                if key not in seen:
                    size += stat.st_size
                    seen.add(key)
    return size


def assert_capacity(roots):
    used = used_bytes(roots)
    if used > STORAGE_CAP_GIB * 2**30:
        raise RuntimeError(f"storage cap {STORAGE_CAP_GIB} GiB exceeded: {used} bytes")
    import shutil
    free = shutil.disk_usage(roots[0]).free
    if free < FREE_RESERVE_GIB * 2**30:
        raise RuntimeError(f"free-space reserve {FREE_RESERVE_GIB} GiB violated: {free} bytes")


def run_one(context, policy, row, repetition, out_root):
    import h5py
    import numpy as np

    started = time.time()
    group = row["source_group"]
    record = context["records"][group]
    protocol_sha = record["protocol_sha256"]
    source = record["source"]
    proposal_seed = record["seed"]
    cid0 = row["candidate_id"]
    cid = repeated_key(protocol_sha, source["task"], group, row["decision_step"],
                       row["slot"], proposal_seed, repetition)
    seed_base = context["plan"]["collection"]["protocol_seed"]

    env, obs, prefix_actions, provenance = runtime.replay_start(
        context, source, record["prefix"], row["decision_step"])
    body, contacts = runtime.physical_mapping(env, runtime.target_body_name(source))
    initial = runtime.capture(env, obs, body, contacts)

    block_path = out_root / "inputs" / (cid0 + ".npz")
    if not block_path.exists():
        raise FileNotFoundError(f"recorded block missing: {block_path}")
    with np.load(block_path) as handle:
        block = handle["executed_actions"]
    if block.shape != (16, 7):
        raise ValueError("recorded block is not 16x7")

    trace = [initial]
    controls, success, dones, returned_dones, continuation = [], [], [], [], []
    endpoints = [0]
    limit = context["plan"]["collection"]["episode_limit"] - row["decision_step"]
    queue = list(block)
    first_seed = None
    for relative in range(limit):
        if not queue:
            cont_seed = new_seed(seed_base, group, row["decision_step"],
                                 row["decision_step"] + relative, repetition)
            if first_seed is None:
                first_seed = cont_seed
            proposal = policy.actions(runtime.observation(obs),
                                      source["task"].replace("_", " "), cont_seed)
            queue = list(proposal["executed_actions"])
            continuation.append({"absolute_step": row["decision_step"] + relative,
                                 "seed": cont_seed})
        action = queue.pop(0)
        obs, _, returned_done, _ = env.step(action.tolist())
        obs = runtime.refreshed_observation(env)
        controls.append(action)
        success.append(bool(env.check_success()))
        dones.append(bool(env.env.done))
        returned_dones.append(bool(returned_done))
        trace.append(runtime.capture(env, obs, body, contacts))
        if (relative + 1) % 16 == 0:
            endpoints.append(relative + 1)
        if bool(env.env.done):
            break
    if len(trace) - 1 not in endpoints:
        endpoints.append(len(trace) - 1)

    metadata = {
        "candidate_id": cid0, "repeat_id": cid, "state_id": row["state_id"],
        "task": source["task"], "source_group": group, "source_demo": source["source_demo"],
        "partition": row["partition"], "decision_step": row["decision_step"],
        "candidate_slot": row["slot"], "repetition": repetition,
        "seed": first_seed, "proposal_seed": proposal_seed,
        "protocol_sha256": protocol_sha, "identity": record["identity"],
        "attempt_id": os.environ.get("CONTROLLED_JOB_ID", "local"),
        "family": "native_policy_sample", "severity": "not_applicable",
        "restoration": "fresh_environment_exact_prefix_replay",
        "prefix_actions_file": record["prefix"]["actions_file"],
        "prefix_actions_sha256": record["prefix"]["actions_sha256"],
        "xml_provenance": provenance,
        "terminal_success": bool(any(success)),
        "steps": len(controls), "fixed_target_available": len(controls) >= 16,
        "first_success_relative_step": next((i + 1 for i, v in enumerate(success) if v), None),
        "termination": "environment_done" if any(dones) else "horizon",
        "continuation": continuation, "seconds": time.time() - started,
        "storage_cap_gib": STORAGE_CAP_GIB,
        "image_policy": "default frames only; physical fields every step",
    }

    target_dir = out_root / "runs" / row["state_id"] / f"r{repetition}"
    target_dir.mkdir(parents=True, exist_ok=True)
    path = target_dir / (cid + ".hdf5")
    if path.exists():
        env.close()
        return {"skipped": True, "repeat_id": cid, "path": str(path)}
    tmp = target_dir / (cid + ".partial.hdf5")
    string = h5py.string_dtype("utf-8")
    with h5py.File(tmp, "x") as handle:
        handle.attrs["metadata"] = json.dumps(metadata)
        inputs = handle.create_group("model_input")
        for key in ("primary_image", "wrist_image", "proprio"):
            inputs.create_dataset(key, data=initial[key])
        inputs.create_dataset("actions", data=block.astype("float32"))
        actions = handle.create_group("actions")
        actions.create_dataset("executed_actions", data=block)
        actions.create_dataset("full_executed", data=np.asarray(controls))
        actions.create_dataset("prefix", data=prefix_actions)
        truth = handle.create_group("truth")
        for name in ("sim_state", "proprio", "object_pose", "finger_contacts"):
            truth.create_dataset(name, data=np.stack([t[name] for t in trace]), compression="gzip")
        truth.create_dataset("controller_json", data=[t["controller_json"] for t in trace],
                             dtype=string, compression="gzip")
        truth.create_dataset("success", data=np.asarray(success, dtype=bool))
        truth.create_dataset("done", data=np.asarray(dones, dtype=bool))
        truth.create_dataset("returned_done", data=np.asarray(returned_dones, dtype=bool))
        truth.attrs["done_semantics"] = "done=robosuite env.done; returned_done=LIBERO step flag"
        images = sorted(set(range(min(16, len(controls)) + 1)) | set(endpoints))
        truth.create_dataset("image_steps", data=images)
        for key in ("primary_image", "wrist_image"):
            truth.create_dataset(key, data=np.stack([trace[i][key] for i in images]),
                                 compression="gzip", compression_opts=4)
        if len(controls) >= 16:
            future = truth.create_group("t_plus_16")
            for key in ("primary_image", "wrist_image", "proprio", "object_pose",
                        "finger_contacts", "sim_state"):
                future.create_dataset(key, data=trace[16][key])
        handle.flush()
    env.close()
    os.replace(tmp, path)
    with path.open("rb") as stream:
        os.fsync(stream.fileno())
    metadata["data_file"] = str(path)
    metadata["data_sha256"] = sha(path)
    metadata["bytes"] = path.stat().st_size
    dump(target_dir / (cid + ".json"), metadata)
    return {"skipped": False, "repeat_id": cid, "path": str(path), "bytes": metadata["bytes"],
            "seconds": metadata["seconds"], "success": metadata["terminal_success"],
            "steps": metadata["steps"], "termination": metadata["termination"]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--states", required=True)
    parser.add_argument("--r", type=int, required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--only-state", default=None)
    args = parser.parse_args()

    context = C.build_context()
    out_root = Path(args.out)
    (out_root / "runs").mkdir(parents=True, exist_ok=True)
    assert_capacity([context["root"], out_root])

    wanted = set(json.loads(Path(args.states).read_text()))
    if args.only_state:
        wanted &= {args.only_state}
    index = json.loads(Path(args.manifest).read_text())
    rows = [r for r in index if r["state_id"] in wanted]

    policy = runtime.Policy(context)
    results = []
    try:
        for state_id in sorted({r["state_id"] for r in rows}):
            for row in sorted([r for r in rows if r["state_id"] == state_id],
                              key=lambda r: r["slot"]):
                try:
                    outcome = run_one(context, policy, row, args.r, out_root)
                except Exception as error:                     # noqa: BLE001
                    outcome = {"error": repr(error), "candidate_id": row["candidate_id"]}
                results.append({"state_id": state_id, "slot": row["slot"], **outcome})
                print(json.dumps(results[-1], default=str), flush=True)
                if args.limit and len(results) >= args.limit:
                    raise SystemExit(0)
    finally:
        policy.close()
        dump(out_root / f"summary_r{args.r}.json",
             {"r": args.r, "results": results, "storage_cap_gib": STORAGE_CAP_GIB})


if __name__ == "__main__":
    main()
