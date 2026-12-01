"""Simulation execution with a separate frozen model interpreter and durable commits."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time
import uuid
import xml.etree.ElementTree as ET

from controlled_common import (append, atomic_bytes, collection_source_selection, committed, digest,
                               dump, evidence, identity, load_context, lock, normalize_source_row,
                               now, protocol_seed, read, sha, storage, sync_directory, target_body_name,
                               extension_identities)
from controlled_contracts import candidate_key, seed_for, validate_candidate_manifest


class Policy:
    def __init__(self, context):
        self.context = context
        self.root = context["root"]
        self.log = (self.root / "logs" / ("model_" + uuid.uuid4().hex + ".log")).open("x", buffering=1)
        # Every child rechecks the physical card. The simulator parent is the only
        # permitted task-owned process on this reservation.
        snapshot = subprocess.check_output(["nvidia-smi"], text=True)
        self.log.write(snapshot)
        paths = context["plan"]["paths"]
        command = [paths["uv"], "run", "--offline", "--no-project", "--python", paths["model_python"],
                   "python", "-B", str(context["repository"] / "controlled_model.py")]
        self.process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                        stderr=self.log, text=True, bufsize=1)
        ready = self.receive()
        if not ready.get("ready"):
            raise RuntimeError(ready)
        dump(self.root / "qa/model_interface.json", {"ready": ready, "time": now(),
             "command": command, "model_log": self.log.name})
        self.counter = 0

    def receive(self):
        for line in self.process.stdout:
            self.log.write(line)
            if line.startswith("@@RESULT@@"):
                result = json.loads(line[len("@@RESULT@@"):])
                if "error" in result:
                    raise RuntimeError(result["error"])
                return result
        raise RuntimeError(f"Frozen model exited {self.process.poll()}. Log {self.log.name}")

    def actions(self, observation, language, seed):
        import numpy as np
        self.counter += 1
        folder = self.root / "tmp/model_queries" / os.environ["CONTROLLED_JOB_ID"]
        folder.mkdir(parents=True, exist_ok=True)
        source = folder / f"{self.counter:07d}_input.npz"
        target = folder / f"{self.counter:07d}_output.npz"
        np.savez_compressed(source, **observation)
        request = {"observation": str(source), "output": str(target), "language": language, "seed": seed}
        self.process.stdin.write(json.dumps(request) + "\n")
        self.process.stdin.flush()
        reply = self.receive()
        append(self.root / "logs/model_queries.jsonl", {"time": now(), "request": request,
               "reply": reply, "parent_job_id": os.environ["CONTROLLED_JOB_ID"],
               "input_sha256": sha(source), "output_sha256": sha(target)})
        with np.load(target) as handle:
            return {key: handle[key].copy() for key in handle.files}

    def close(self):
        if self.process.poll() is None:
            self.process.stdin.write('{"shutdown":true}\n')
            self.process.stdin.flush()
            self.process.wait(timeout=120)
        self.log.close()


def observation(obs):
    import numpy as np
    # LIBERO returns OpenGL convention. Match existing validated project policy
    # inputs by flipping exactly once, cfg.flip_images is False.
    return {"primary_image": np.ascontiguousarray(obs["agentview_image"][::-1]),
            "wrist_image": np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1]),
            "proprio": np.concatenate([obs["robot0_gripper_qpos"], obs["robot0_eef_pos"],
                                        obs["robot0_eef_quat"]]).astype(np.float64)}


def refreshed_observation(env):
    """Read all enabled observables after the simulation state has settled."""
    import mujoco
    render_context = env.sim._render_context_offscreen
    render_context.gl_ctx.make_current()
    mujoco.mjr_finish()
    observations = env.env._get_observations(force_update=True)
    mujoco.mjr_finish()
    return observations


def serialize_state(value):
    import numpy as np
    if isinstance(value, np.ndarray):
        return {"dtype": value.dtype.str, "shape": list(value.shape), "values": value.tolist()}
    if isinstance(value, np.generic):
        return value.item()
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, (list, tuple)):
        return [serialize_state(v) for v in value]
    if isinstance(value, dict):
        return {str(k): serialize_state(v) for k, v in value.items()}
    return {"type": type(value).__module__ + "." + type(value).__name__,
            "state": {key: serialize_state(v) for key, v in vars(value).items()
                      if key in ("goal", "start", "step", "order", "dim", "ori_interpolate", "total_steps")}}


def controller_state(env):
    robot = env.env.robots[0]
    controller = robot.controller
    names = ("goal_pos", "goal_ori", "goal_qpos", "kp", "kd", "interpolator_pos", "interpolator_ori",
             "ori_ref", "relative_ori", "initial_joint", "control_dim", "new_update")
    result = {key: serialize_state(getattr(controller, key)) for key in names if hasattr(controller, key)}
    result["gripper_current_action"] = serialize_state(robot.gripper.current_action)
    result["environment_time"] = serialize_state(getattr(env.env, "cur_time", None))
    result["environment_timestep"] = serialize_state(getattr(env.env, "timestep", None))
    result["python_random"] = serialize_state(random.getstate())
    import numpy as np
    result["numpy_random"] = serialize_state(np.random.get_state())
    return result


def source_xml(source, context):
    import h5py
    with h5py.File(source["source_path"], "r") as handle:
        group = handle["data"][source["demo"]]
        xml = group.attrs["model_file"]
        if isinstance(xml, bytes):
            xml = xml.decode()
        initial = group["states"][0]
    if hashlib.sha256(xml.encode()).hexdigest() != source["xml_sha256"]:
        raise ValueError("Source scene XML changed")
    tree = ET.fromstring(xml)
    assets = Path(context["plan"]["paths"]["simulation_root"]) / "liberoplus/liberoplus/assets"
    import robosuite
    robosuite_assets = Path(robosuite.__file__).parent / "models/assets"
    mappings = []
    for element in tree.iter():
        filename = element.get("file")
        if filename is None:
            continue
        if "/assets/" not in filename:
            raise ValueError(f"Unresolved source XML asset {filename}")
        asset_root = robosuite_assets if "/robosuite/models/assets/" in filename else assets
        destination = asset_root / filename.split("/assets/", 1)[1]
        destination = destination.resolve()
        if asset_root.resolve() not in destination.parents or not destination.is_file():
            raise ValueError(f"Missing/outside source XML asset {destination}")
        element.set("file", str(destination))
        mappings.append({"original": filename, "local": str(destination), "sha256": sha(destination)})
    rewritten = ET.tostring(tree, encoding="unicode")
    return rewritten, initial, mappings


def new_environment(context, source):
    import numpy as np
    from liberoplus.liberoplus.envs import OffScreenRenderEnv
    source = normalize_source_row(source)
    xml, initial, mappings = source_xml(source, context)
    random.seed(195)
    np.random.seed(195)
    env = OffScreenRenderEnv(bddl_file_name=source["bddl_path"], camera_heights=224, camera_widths=224,
                             render_gpu_device_id=int(os.environ["MUJOCO_EGL_DEVICE_ID"]))
    env.seed(195)
    env.reset()
    env.reset_from_xml_string(xml)
    env.set_init_state(initial)
    obs = refreshed_observation(env)
    if env.sim.get_state().flatten().shape != initial.shape:
        raise ValueError("Source XML/state dimensions differ")
    settling_states = [env.sim.get_state().flatten().copy()]
    for _ in range(context["execution"]["settling_steps"]):
        obs, _, returned_done, _ = env.step(context["execution"]["settling_action"])
        obs = refreshed_observation(env)
        settling_states.append(env.sim.get_state().flatten().copy())
        if bool(env.env.done):
            raise RuntimeError("True termination during initialization settling")
    provenance = {"source_xml_sha256": source["xml_sha256"],
                  "resolved_xml_sha256": hashlib.sha256(xml.encode()).hexdigest(),
                  "asset_remapping": mappings, "settling_steps": len(settling_states) - 1}
    return env, obs, provenance, np.stack(settling_states)


def capture(env, obs, body_id, contacts):
    import numpy as np
    item = observation(obs)
    sim = env.sim
    object_geoms, fingers = contacts
    item.update(sim_state=sim.get_state().flatten().copy(),
                object_pose=np.concatenate([sim.data.body_xpos[body_id], sim.data.body_xquat[body_id]]),
                finger_contacts=np.asarray([any((int(c.geom1) in object_geoms and int(c.geom2) in finger)
                                               or (int(c.geom2) in object_geoms and int(c.geom1) in finger)
                                               for c in sim.data.contact[:sim.data.ncon]) for finger in fingers], dtype=bool),
                controller_json=json.dumps(controller_state(env), sort_keys=True, separators=(",", ":")))
    return item


def physical_mapping(env, target_body):
    model = env.sim.model
    body = model.body_name2id(target_body)
    descendants = {body}
    for child in range(model.nbody):
        parent = child
        while parent > 0:
            if parent == body:
                descendants.add(child)
                break
            parent = int(model.body_parentid[parent])
    geoms = {i for i in range(model.ngeom) if int(model.geom_bodyid[i]) in descendants}
    gripper = env.env.robots[0].gripper
    fingers = [{model.geom_name2id(name) for name in gripper.important_geoms[key]}
               for key in ("left_finger", "right_finger")]
    return body, (geoms, fingers)


def prefix(context, policy, source):
    import numpy as np
    source = normalize_source_row(source)
    root = context["root"]
    prefix_directory = root / "manifests/prefixes" / context["code"]["collection_sha256"]
    path = prefix_directory / (source["source_group"] + ".json")
    if path.exists():
        saved = read(path)
        if saved["identity"] != identity(context):
            raise ValueError("Prefix identity conflict")
        if sha(saved["actions_file"]) != saved["actions_sha256"]:
            raise ValueError("Prefix hash conflict")
        return saved
    env, obs, provenance, settling = new_environment(context, source)
    actions, states, successes, dones = [], [env.sim.get_state().flatten().copy()], [], []
    excluded = []
    decision_steps = context["plan"]["collection"]["decision_steps"]
    maximum = max(decision_steps)
    try:
        queue = []
        for step in range(maximum):
            if env.check_success():
                excluded = [{"decision_step": t, "reason": "prefix_already_successful"}
                            for t in decision_steps if t >= step]
                break
            if not queue:
                seed = 195
                chunk = policy.actions(observation(obs), source["task"].replace("_", " "), seed)
                queue = list(chunk["executed_actions"])
            action = queue.pop(0)
            obs, _, returned_done, _ = env.step(action.tolist())
            obs = refreshed_observation(env)
            actions.append(action)
            states.append(env.sim.get_state().flatten().copy())
            successes.append(bool(env.check_success()))
            dones.append(bool(env.env.done))
            if bool(env.env.done):
                excluded = [{"decision_step": t, "reason": "prefix_true_termination"}
                             for t in decision_steps if t > step]
                break
        arrays = prefix_directory / (source["source_group"] + ".npz")
        arrays.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(arrays, actions=np.asarray(actions).reshape(-1, 7), sim_states=np.stack(states),
                            success=np.asarray(successes), done=np.asarray(dones), settling_states=settling)
        saved = {"identity": identity(context), "source": source, "provenance": provenance,
                 "actions_file": str(arrays), "actions_sha256": sha(arrays), "steps": len(actions),
                 "excluded_branch_points": excluded,
                  "available_steps": [t for t in decision_steps
                                     if t <= len(actions) and not any(successes[:t]) and not any(dones[:t])],
                 "time": now()}
        dump(path, saved)
        return saved
    finally:
        env.close()


def replay_start(context, source, prefix_record, decision_step):
    import numpy as np
    env, obs, provenance, settling = new_environment(context, source)
    with np.load(prefix_record["actions_file"]) as handle:
        actions = handle["actions"][:decision_step].copy()
        reference = handle["sim_states"][:decision_step + 1].copy()
        if not np.array_equal(settling, handle["settling_states"]):
            env.close()
            raise RuntimeError("Fresh environment settling trajectory differs")
    if not np.array_equal(env.sim.get_state().flatten(), reference[0]):
        env.close()
        raise RuntimeError("Fresh environment policy initial state differs")
    for step, action in enumerate(actions):
        obs, _, returned_done, _ = env.step(action.tolist())
        obs = refreshed_observation(env)
        if bool(env.env.done) or not np.array_equal(env.sim.get_state().flatten(), reference[step + 1]):
            env.close()
            raise RuntimeError(f"Fresh environment prefix mismatch at {step}")
    if env.check_success():
        env.close()
        raise RuntimeError("Already successful branch state")
    return env, obs, actions, provenance


def branch(context, policy, source, prefix_record, step, slot, repeat=None, proposal=None,
           retain_all_images=False, stage_only=False):
    import h5py
    import numpy as np
    root = context["root"]
    source = normalize_source_row(source)
    seed = seed_for(protocol_seed(context), source["source_group"], step, slot)
    cid = candidate_key(context["protocol_sha256"], source["task"], source["source_group"], step, slot, seed)
    sid = "state_" + digest([context["protocol_sha256"], source["task"], source["source_group"], step])[:32]
    commit_path = root / "manifests/commits" / (cid + ".json")
    if repeat is None and commit_path.exists():
        from controlled_common import check_artifact
        record = read(commit_path)
        if record["identity"] != identity(context):
            raise ValueError("Existing candidate execution identity differs")
        return check_artifact(root, record)
    if time.time() + 120 > float(os.environ["CONTROLLED_JOB_DEADLINE"]):
        raise RuntimeError("Insufficient reservation to begin another complete branch")
    space = storage(root)
    if space["retained_bytes"] > 127 * 2**30 or space["filesystem_free_bytes"] < 31 * 2**30:
        raise RuntimeError("Storage boundary reached before new branch")
    attempt = uuid.uuid4().hex
    started = time.time()
    attempt_dir = root / "tmp/attempts" / attempt
    attempt_dir.mkdir(parents=True)
    env = None
    metadata = {"candidate_id": cid, "state_id": sid, "task": source["task"],
                 "source_group": source["source_group"], "source_demo": source["source_demo"],
                 "source_demo_id": source["source_demo_id"], "partition": source["partition"],
                 "pilot": source["pilot"], "decision_step": step,
                 "source_path": source["source_path"], "source_file_sha256": source["source_file_sha256"],
                 "bddl_path": source["bddl_path"], "bddl_sha256": source["bddl_sha256"],
                 "initial_state_sha256": source["initial_state_sha256"],
                "candidate_slot": slot, "seed": seed, "protocol_sha256": context["protocol_sha256"],
                "identity": identity(context), "source": source, "attempt_id": attempt,
                "repeat_mode": repeat, "family": "native_policy_sample", "severity": "not_applicable"}
    append(root / "logs/attempts.jsonl", {**metadata, "status": "started", "time": now(),
           "parent_job_id": os.environ["CONTROLLED_JOB_ID"]})
    try:
        env, obs, prefix_actions, provenance = replay_start(context, source, prefix_record, step)
        metadata["xml_provenance"] = provenance
        if proposal is None:
            proposal = policy.actions(observation(obs), source["task"].replace("_", " "), seed)
        body, contacts = physical_mapping(env, target_body_name(source))
        initial = capture(env, obs, body, contacts)
        metadata["actual_branch_state_sha256"] = hashlib.sha256(initial["sim_state"].tobytes()).hexdigest()
        metadata["initial_observation_sha256"] = digest({key: hashlib.sha256(initial[key].tobytes()).hexdigest()
                                                        for key in ("primary_image", "wrist_image", "proprio")})
        metadata["controller_at_start_sha256"] = hashlib.sha256(initial["controller_json"].encode()).hexdigest()
        metadata["restoration"] = "fresh_environment_exact_prefix_replay"
        trace = [initial]
        controls, success, dones, returned_dones, continuation = [], [], [], [], []
        endpoints = [0]
        limit = context["plan"]["collection"]["episode_limit"] - step
        queue = list(proposal["executed_actions"])
        for relative in range(limit):
            if not queue:
                # Common external randomness depends on absolute decision time.
                continuation_seed = seed_for(protocol_seed(context),
                                             source["source_group"], [step, step + relative])
                block = policy.actions(observation(obs), source["task"].replace("_", " "), continuation_seed)
                queue = list(block["executed_actions"])
                continuation.append({"absolute_step": step + relative, "seed": continuation_seed})
            action = queue.pop(0)
            obs, _, returned_done, _ = env.step(action.tolist())
            obs = refreshed_observation(env)
            controls.append(action)
            success.append(bool(env.check_success()))
            dones.append(bool(env.env.done))
            returned_dones.append(bool(returned_done))
            trace.append(capture(env, obs, body, contacts))
            if (relative + 1) % 16 == 0:
                endpoints.append(relative + 1)
            # Success does not truncate the fixed 16-step consequence window.
            if bool(env.env.done):
                break
        if len(trace) - 1 not in endpoints:
            endpoints.append(len(trace) - 1)
        metadata.update(terminal_success=bool(any(success)), steps=len(controls),
                        fixed_target_available=len(controls) >= 16,
                        first_success_absolute_step=next((step + i + 1 for i, value in enumerate(success) if value), None),
                        termination="environment_done" if any(dones) else "horizon",
                        continuation=continuation, prefix=prefix_record,
                        seconds=time.time() - started, candidate_order=sorted(range(4), key=lambda i: digest([sid, "display", i])))
        path = attempt_dir / "branch.hdf5"
        string = h5py.string_dtype("utf-8")
        with h5py.File(path, "x") as handle:
            handle.attrs["metadata"] = json.dumps(metadata)
            inputs = handle.create_group("model_input")
            for key in ("primary_image", "wrist_image", "proprio"):
                inputs.create_dataset(key, data=initial[key])
            inputs.create_dataset("actions", data=proposal["model_actions"])
            inputs.create_dataset("bfloat16_bits", data=proposal["model_bfloat16_bits"])
            actions = handle.create_group("actions")
            for name, value in proposal.items():
                actions.create_dataset(name, data=value)
            actions.create_dataset("prefix", data=prefix_actions)
            actions.create_dataset("full_executed", data=np.asarray(controls))
            truth = handle.create_group("truth")
            for name in ("sim_state", "proprio", "object_pose", "finger_contacts"):
                truth.create_dataset(name, data=np.stack([t[name] for t in trace]), compression="gzip")
            truth.create_dataset("controller_json", data=[t["controller_json"] for t in trace], dtype=string,
                                 compression="gzip")
            truth.create_dataset("success", data=np.asarray(success, dtype=bool))
            truth.create_dataset("done", data=np.asarray(dones, dtype=bool))
            truth.create_dataset("returned_done", data=np.asarray(returned_dones, dtype=bool))
            truth.attrs["done_semantics"] = "done=underlying robosuite env.done; returned_done=LIBERO step success flag"
            images = sorted(set(range(min(16, len(controls)) + 1)) | set(endpoints))
            if repeat is not None or retain_all_images:
                images = list(range(len(trace)))
            truth.create_dataset("image_steps", data=images)
            for key in ("primary_image", "wrist_image"):
                truth.create_dataset(key, data=np.stack([trace[i][key] for i in images]), compression="gzip", compression_opts=4)
            if len(controls) >= 16:
                future = truth.create_group("t_plus_16")
                for key in ("primary_image", "wrist_image", "proprio", "object_pose", "finger_contacts", "sim_state"):
                    future.create_dataset(key, data=trace[16][key])
            if not any(dones) and len(controls) != limit:
                raise ValueError("Continuation must retain every step to the shared episode limit")
            handle.flush()
        with path.open("rb") as stream:
            os.fsync(stream.fileno())
        validate_candidate_manifest(metadata)
        with h5py.File(path, "r") as handle:
            if handle["actions/executed_actions"].shape != (16, 7) or len(handle["truth/sim_state"]) != len(controls) + 1:
                raise ValueError("Branch contract incomplete")
        if repeat is not None or stage_only:
            metadata["data_file"] = str(path)
            metadata["data_sha256"] = sha(path)
            dump(attempt_dir / "repeat.json", metadata)
            return metadata
        if not metadata["fixed_target_available"]:
            dump(attempt_dir / "anomaly.json", metadata)
            append(root / "qa/anomalies.jsonl", {**metadata, "reason": "true_termination_before_fixed_t16",
                   "retained_path": str(path)})
            return metadata
        destination_dir = root / "raw" / source["task"] / source["partition"] / source["source_group"] / sid
        destination_dir.mkdir(parents=True, exist_ok=True)
        destination = destination_dir / (cid + ".hdf5")
        manifest = destination_dir / (cid + ".json")
        with lock(root / "manifests/commit.lock"):
            if commit_path.exists() or destination.exists() or manifest.exists():
                raise RuntimeError("Candidate commit conflict, attempt retained")
            os.rename(path, destination)
            sync_directory(destination.parent)
            metadata["data_file"] = str(destination)
            metadata["data_sha256"] = sha(destination)
            dump(manifest, metadata)
            record = {"candidate_id": cid, "state_id": sid, "identity": identity(context), "attempt_id": attempt,
                      "data": {"path": str(destination.relative_to(root)), "sha256": sha(destination)},
                      "manifest": {"path": str(manifest.relative_to(root)), "sha256": sha(manifest)},
                      "committed_at": now()}
            dump(commit_path, record)
        append(root / "logs/attempts.jsonl", {"candidate_id": cid, "attempt_id": attempt,
               "status": "committed", "seconds": time.time() - started, "time": now(),
               "parent_job_id": os.environ["CONTROLLED_JOB_ID"]})
        print(json.dumps({"candidate_id": cid, "steps": len(controls), "success": any(success),
                          "seconds": time.time() - started, "bytes": destination.stat().st_size}), flush=True)
        return metadata
    except Exception as error:
        dump(attempt_dir / "failure.json", {**metadata, "error": repr(error), "time": now()})
        append(root / "logs/attempts.jsonl", {"candidate_id": cid, "attempt_id": attempt,
               "status": "failed", "error": repr(error), "time": now(),
               "parent_job_id": os.environ["CONTROLLED_JOB_ID"]})
        raise
    finally:
        if env is not None:
            env.close()


def collect(context, sources, stage):
    root = context["root"]
    authorized_stages = set(context["execution"].get("authorized_stages", []))
    if stage not in authorized_stages:
        raise RuntimeError(f"Execution authorization does not permit stage {stage}")
    if stage == "collect-full":
        gate_path = root / "qa/pilot_gate.json"
        if not gate_path.exists():
            raise RuntimeError("Pilot gate evidence is missing")
        gate = read(gate_path)
        current_identity = identity(context)
        identities = extension_identities(context)
        if gate.get("status") != "pass":
            if gate.get("status") != "fail":
                raise RuntimeError("Pilot gate has no terminal status")
        if gate.get("identity") != identities["pilot"]:
            raise RuntimeError("Pilot gate identity differs from the immutable pilot parent")
    restore_path = root / ("qa/restoration_full.json" if stage == "collect-full" else "qa/restoration.json")
    restore = read(restore_path)
    if restore.get("status") != "pass" or restore["identity"] != identity(context):
        raise RuntimeError("Measured restoration required before collection")
    selected, selection = collection_source_selection(root, sources, stage)
    if stage == "collect-full" and selection["selected_groups"] != 60:
        raise RuntimeError("Full extension must select exactly the remaining 60 formal source groups")
    if selection["unassigned_groups"] or selection["pilot_groups_recollected"]:
        raise RuntimeError("Collection source selection includes unassigned or repeated groups")
    if not {r["source_group"] for r in selected} <= set(restore["verified_source_group_ids"]):
        raise RuntimeError("Restoration evidence does not cover requested source groups")
    policy = Policy(context)
    try:
        for source in selected:
            p = prefix(context, policy, source)
            for step in p["available_steps"]:
                for slot in range(4):
                    branch(context, policy, source, p, step, slot)
    finally:
        policy.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("restore-check", "collect-pilot", "collect-full"))
    parser.add_argument("--protocol", required=True)
    parser.add_argument("--execution", required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--sources", required=True)
    parser.add_argument("--phase", choices=("engineering", "pilot", "full"), default="pilot")
    args = parser.parse_args()
    context = load_context(args)
    sources = read(args.sources)
    if Path(args.sources).resolve() != (context["root"] / "manifests/sources.json").resolve():
        raise ValueError("Explicit source whitelist differs")
    if args.stage == "restore-check":
        from controlled_restore import run
        run(context, sources, args.phase)
    else:
        collect(context, sources, args.stage)


if __name__ == "__main__":
    main()
