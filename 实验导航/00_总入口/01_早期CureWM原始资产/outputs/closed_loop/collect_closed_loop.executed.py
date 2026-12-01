"""Bounded natural-failure probe with independent, resumable closed-loop storage."""

import argparse
from collections import deque
import hashlib
import io
import json
import os
from pathlib import Path
import random
import selectors
import subprocess
import time
import traceback

import h5py
import numpy as np
from PIL import Image

from collect_pilot import ROOT, file_sha256, save_episode, unpack_obs, video
from visibility import StateReader, compare
from liberoplus.liberoplus.envs import OffScreenRenderEnv


class Policy:
    def __init__(self, out):
        self.log = (ROOT / "logs/closed_loop_worker.log").open("a", buffering=1)
        self.process = subprocess.Popen(
            ["bash", str(ROOT / "scripts/run_model.sh"), str(ROOT / "scripts/closed_loop_worker.py")],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log, text=True, bufsize=1)
        self.buffer = b""
        try:
            self.ready = self.read(timeout=600)
        except Exception:
            self.close()
            raise
        if not self.ready.get("ready"):
            raise RuntimeError(self.ready)
        (out / "runtime.json").write_text(json.dumps(self.ready, indent=2) + "\n")

    def read(self, timeout=120):
        deadline = time.monotonic() + timeout
        selector = selectors.DefaultSelector()
        selector.register(self.process.stdout, selectors.EVENT_READ)
        try:
            while True:
                if b"\n" not in self.buffer:
                    remaining = deadline-time.monotonic()
                    if remaining <= 0 or not selector.select(remaining):
                        raise TimeoutError(f"Owned policy PID {self.process.pid} response exceeded {timeout}s")
                    chunk = os.read(self.process.stdout.fileno(), 65536)
                    if not chunk:
                        raise RuntimeError(f"Owned worker exited: {self.process.poll()}")
                    self.buffer += chunk
                    continue
                raw, self.buffer = self.buffer.split(b"\n", 1)
                line = raw.decode(errors="replace") + "\n"
                self.log.write(line)
                if line.startswith("@@RESULT@@"):
                    reply = json.loads(line[10:])
                    if "error" in reply:
                        raise RuntimeError(reply["error"])
                    return reply
        finally:
            selector.close()

    def query(self, item, language, seed, path):
        observation = ROOT / "outputs/closed_loop/bridge.npz"
        np.savez_compressed(observation, primary_image=item["primary"],
                            wrist_image=item["wrist"], proprio=item["proprio"])
        self.process.stdin.write(json.dumps({
            "observation": str(observation), "output": str(path),
            "language": language, "seed": seed}) + "\n")
        self.process.stdin.flush()
        result = self.read()
        with np.load(path) as data:
            actions = data["physical_actions"].copy()
        result["artifact_sha256"] = file_sha256(path)
        return actions, result

    def close(self):
        if self.process.poll() is None:
            self.process.stdin.write('{"shutdown":true}\n')
            self.process.stdin.flush()
            try:
                self.process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                self.process.terminate()
                try:
                    self.process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait(timeout=10)
        self.log.write(json.dumps({"owned_worker_returncode": self.process.returncode}) + "\n")
        self.log.close()


def sources_for(task):
    path = ROOT / "data/multitask/full" / task / "index.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return sorted([r for r in rows if r["family"] == "nominal" and r["success"]],
                  key=lambda r: int(r["case_id"].split("_")[1]))


def summarize(rows, plan, errors):
    # Bootstrap sources, retaining all seeds of each initial state.
    from metrics import bootstrap
    total = len(rows)
    failures = sum(not r["success"] for r in rows)
    rate = failures / total if total else None
    z = 1.959963984540054
    if total:
        center = (rate + z*z/(2*total)) / (1 + z*z/total)
        half = z * np.sqrt(rate*(1-rate)/total + z*z/(4*total*total)) / (1 + z*z/total)
        wilson = [center-half, center+half]
    else:
        wilson = None
    decision = ("continue_57_sources_3_seeds" if rate is not None and rate > .2
                else "expand_5_to_10_seeds_target_100_failures" if rate is not None and rate >= .05
                else "stop_below_5_percent" if rate is not None else "no_valid_episodes")
    report = {
        "planned": len(plan), "completed": total, "failures": failures, "successes": total-failures,
        "failure_rate": rate, "failure_rate_wilson95_episode_independence_assumption": wilson,
        "source_bootstrap": bootstrap(rows, lambda x: np.mean([not r["success"] for r in x]) if x else None),
        "independent_sources": len({r["source_demo_id"] for r in rows}),
        "failure_sources": len({r["source_demo_id"] for r in rows if not r["success"]}),
        "decision": decision if total == len(plan) else "probe_incomplete",
        "projected_decision_at_current_rate": decision,
        "errors": errors,
        "errors_count": len(errors),
        "sufficient_for_architecture_conclusion": failures >= 50 and len({
            r["source_demo_id"] for r in rows if not r["success"]}) >= 10,
        "paired_E1_gap": None, "E4_sensitivity_ratio": None,
        "paired_metrics_reason": "No controlled successful counterpart exists for closed-loop outcomes",
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    report["by_task"] = {}
    for task in sorted({p["task"] for p in plan}):
        selected = [r for r in rows if r["task"] == task]
        report["by_task"][task] = {
            "completed": len(selected), "failures": sum(not r["success"] for r in selected),
            "failure_rate": np.mean([not r["success"] for r in selected]) if selected else None,
            "source_bootstrap": bootstrap(selected, lambda x: np.mean([not r["success"] for r in x]) if x else None)}
    return report


def run_episode(env, policy, task, source, seed, output, common):
    demo = source["case_id"].split("_nominal")[0]
    source_path = ROOT / "data/source" / f"{task['task']}_demo.hdf5"
    with h5py.File(source_path, "r") as h:
        initial = h["data"][demo]["states"][0]
    initial_sha = hashlib.sha256(initial.tobytes()).hexdigest()
    if initial_sha != source["initial_state_sha256"]:
        raise ValueError("Initial state differs from qualified source")
    env.seed(0)
    random.seed(0)
    np.random.seed(0)
    env.reset()
    obs = env.set_init_state(initial)
    case_id = f"{task['task']}__{demo}__seed{seed}"
    frames, wrists, proprio, states, actions, success_steps, queries = [], [], [], [], [], [], []
    queue = deque(maxlen=16)
    started = time.monotonic()
    reason = "policy_horizon_300"
    for t in range(311):
        item = unpack_obs(obs)
        frames.append(item["primary"])
        wrists.append(item["wrist"])
        proprio.append(item["proprio"])
        states.append(env.sim.get_state().flatten().copy())
        if t == 310:
            break
        random.seed(0)
        np.random.seed(0)
        if t < 10:
            action = np.array([0, 0, 0, 0, 0, 0, -1.])
        else:
            if not queue:
                path = ROOT / "outputs/closed_loop/parallel_queries" / case_id / f"t{t:03d}.npz"
                chunk, result = policy.query(item, task["language"], seed, path)
                queue.extend(chunk)
                queries.append({"t": t, "seed": seed, **result})
                print(json.dumps({"query": case_id, "t": t, "seconds": result["seconds"]}), flush=True)
            action = queue.popleft()
        obs, _, done, _ = env.step(action.tolist())
        actions.append(np.asarray(action))
        success_steps.append(bool(env.check_success()))
        if t >= 10 and done:
            reason = "check_success" if success_steps[-1] else "environment_done_without_success"
            terminal = unpack_obs(obs)
            frames.append(terminal["primary"])
            wrists.append(terminal["wrist"])
            proprio.append(terminal["proprio"])
            states.append(env.sim.get_state().flatten().copy())
            break
    assert len(states) == len(actions) + 1
    success = any(success_steps)
    reader = StateReader(env, task["target_body"])
    visibility = []
    for query in queries:
        t0 = query["t"]
        end = min(t0+16, len(states)-1)
        channels = compare(reader.read(states[end]), reader.read(states[t0]), task["task"])
        channels.update(t0=t0, future_t=end, reference="within_trajectory_temporal_change",
                        paired_failure_visibility=False)
        visibility.append(channels)
    result = {
        "frames": np.stack(frames), "wrist_frames": np.stack(wrists),
        "proprio": np.stack(proprio), "sim_states": np.stack(states),
        "success_steps": np.asarray(success_steps, bool), "success": success,
        "contacts": np.zeros(len(actions), bool),
    }
    row = {
        **common, "case_id": case_id, "task": task["task"], "language": task["language"],
        "source_demo_id": source["source_demo_id"], "source_split": source["split"],
        "source_demo": demo, "seed": seed, "environment_seed": 0,
        "reset_numpy_seed": 0,
        "initial_state_sha256": initial_sha, "source_sha256": source["source_sha256"],
        "bddl_sha256": task["bddl_sha256"], "provenance": "closed_loop_policy",
        "success": success, "steps": len(actions), "policy_steps": max(0, len(actions)-10),
        "termination_reason": reason, "failure_onset_t": None,
        "trajectory": f"episodes/{case_id}.hdf5", "queries": queries,
        "visibility": visibility, "seconds": time.monotonic()-started,
        "contacts_legacy_placeholder": True,
        "contact_source": "visibility contains real separate finger/object collision bits; contacts legacy field unused",
    }
    path = output / row["trajectory"]
    save_episode(path, np.asarray(actions), result, row)
    with h5py.File(path, "a") as h:
        h.create_dataset("terminal_proprio", data=result["proprio"][-1])
    row["artifact_sha256"] = file_sha256(path)
    if not success:
        path = ROOT / "outputs/closed_loop/videos" / f"{case_id}.mp4"
        video(path, np.concatenate([result["frames"], result["wrist_frames"]], axis=2))
        row["video"] = str(path)
        row["video_sha256"] = file_sha256(path)
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=["probe", "full"], default="probe")
    parser.add_argument("--seeds", nargs="+", type=int, default=[195, 196, 197])
    parser.add_argument("--max-episodes", type=int)
    args = parser.parse_args()
    output = ROOT / "data/closed_loop"
    report_dir = ROOT / "outputs/closed_loop"
    output.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((ROOT / "configs/diagnosis_collection.json").read_text())
    tasks = cfg["tasks"]
    if args.phase == "probe":
        tasks = [t for t in tasks if t["task"] in {
            "put_the_bowl_on_the_plate", "put_the_wine_bottle_on_the_rack"}]
    checkpoint = ROOT / "models/libero/policy.pt"
    weights_sha = file_sha256(checkpoint)
    expected = json.loads((ROOT / "configs/download_manifest.json").read_text())[
        "models/libero/policy.pt"]["sha256"]
    if weights_sha != expected:
        raise RuntimeError("Released model SHA mismatch")
    common = {
        "protocol_version": "closed-loop-v2-fixed-reset",
        "weights_sha256": weights_sha, "weights": str(checkpoint),
        "collection_code_sha256": file_sha256(Path(__file__)),
        "worker_code_sha256": file_sha256(ROOT / "scripts/closed_loop_worker.py"),
        "visibility_config_sha256": file_sha256(ROOT / "configs/diagnosis_visibility.json"),
        "generation": "parallel_5_steps", "ar_future_prediction": False, "ar_value_prediction": False,
        "render_resolution": 256, "initial_settling_steps": 10, "max_policy_steps": 300,
        "chunk_size": 16, "num_open_loop_steps": 16, "randomize_seed": False,
        "cuda_visible_devices": os.environ["CUDA_VISIBLE_DEVICES"],
        "egl_physical_device": os.environ["MUJOCO_EGL_DEVICE_ID"],
        "execution_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
    }
    plan = [{"task": task["task"], "source": source, "seed": seed}
            for task in tasks for source in sources_for(task["task"]) for seed in args.seeds]
    # Persist the complete plan before any episode labels are observed.
    plan_path = report_dir / f"{args.phase}_plan.json"
    plan_record = {"phase": args.phase, "plan": plan, "protocol": common,
                   "requested_probe_episodes": 60 if args.phase == "probe" else None}
    if plan_path.exists():
        previous = json.loads(plan_path.read_text())
        if previous != plan_record:
            raise RuntimeError("Resume plan/protocol differs; use an explicit new phase")
    else:
        plan_path.write_text(json.dumps(plan_record, indent=2) + "\n")
    index = output / "index.jsonl"
    rows = [json.loads(line) for line in index.read_text().splitlines()] if index.exists() else []
    existing = {r["case_id"]: r for r in rows}
    errors_path = report_dir / "errors.jsonl"
    errors = [json.loads(line) for line in errors_path.read_text().splitlines()] if errors_path.exists() else []
    policy = None
    env = None
    current_task = None
    executed = 0
    selected_ids = {f"{p['task']}__{p['source']['case_id'].split('_nominal')[0]}__seed{p['seed']}" for p in plan}
    try:
        for entry in plan:
            task = next(t for t in tasks if t["task"] == entry["task"])
            demo = entry["source"]["case_id"].split("_nominal")[0]
            case_id = f"{task['task']}__{demo}__seed{entry['seed']}"
            if case_id in existing:
                row = existing[case_id]
                if any(row.get(k) != value for k, value in common.items()):
                    raise RuntimeError("Resume metadata differs: " + case_id)
                if file_sha256(output / row["trajectory"]) != row["artifact_sha256"]:
                    raise RuntimeError("Resume trajectory checksum differs: " + case_id)
                for q in row["queries"]:
                    if file_sha256(Path(q["artifact"])) != q["artifact_sha256"]:
                        raise RuntimeError("Resume query checksum differs: " + case_id)
                continue
            if policy is None:
                policy = Policy(report_dir)
            try:
                if current_task != task["task"]:
                    if env is not None:
                        env.close()
                    random.seed(0)
                    np.random.seed(0)
                    env = OffScreenRenderEnv(
                        bddl_file_name=task["bddl"], camera_heights=256, camera_widths=256,
                        render_gpu_device_id=int(os.environ["MUJOCO_EGL_DEVICE_ID"]))
                    current_task = task["task"]
                row = run_episode(env, policy, task, entry["source"], entry["seed"], output, common)
                with index.open("a") as stream:
                    stream.write(json.dumps(row) + "\n")
                    stream.flush()
                    os.fsync(stream.fileno())
                rows.append(row)
                existing[case_id] = row
                print(json.dumps({k: row[k] for k in (
                    "case_id", "success", "steps", "termination_reason", "seconds")}), flush=True)
                executed += 1
            except Exception:
                error = {"case_id": case_id, "error": traceback.format_exc(),
                         "classification": "execution_error_not_natural_failure"}
                errors.append(error)
                with errors_path.open("a") as stream:
                    stream.write(json.dumps(error) + "\n")
                print(json.dumps(error), flush=True)
                # Fail closed rather than continue with a possibly broken policy or simulator.
                raise
            finally:
                selected = [r for r in rows if r["case_id"] in selected_ids]
                report = summarize(selected, plan, errors)
                (report_dir / f"{args.phase}_summary.json").write_text(json.dumps(report, indent=2) + "\n")
            if args.max_episodes and executed >= args.max_episodes:
                break
    finally:
        if env is not None:
            env.close()
        if policy is not None:
            policy.close()
    selected = [r for r in rows if r["case_id"] in selected_ids]
    report = summarize(selected, plan, errors)
    report.update(executed_this_run=executed, skipped_this_run=len(selected)-executed)
    (report_dir / f"{args.phase}_summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
