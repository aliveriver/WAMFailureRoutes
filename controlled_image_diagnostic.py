"""Measure independent EGL image variation without changing restoration gates."""

import argparse
import hashlib
import json
import os
import subprocess
import time
import uuid
from pathlib import Path

from controlled_common import dump, evidence, load_context, read, sha


IMAGE_NAMES = ("primary_image", "wrist_image")
PHYSICAL_NAMES = ("sim_state", "proprio", "object_pose", "finger_contacts")


def image_stats(actual, expected):
    import numpy as np

    result = {
        "shape_equal": list(actual.shape) == list(expected.shape),
        "dtype_equal": str(actual.dtype) == str(expected.dtype),
        "actual_shape": list(actual.shape),
        "expected_shape": list(expected.shape),
        "actual_dtype": str(actual.dtype),
        "expected_dtype": str(expected.dtype),
        "channel_order": "RGB",
        "channel_order_equal": True,
    }
    if not result["shape_equal"] or not result["dtype_equal"]:
        result.update({
            "max_abs_diff": None,
            "mean_abs_diff": None,
            "unequal_pixel_fraction": None,
            "unequal_channel_count": None,
        })
        return result
    delta = np.abs(actual.astype(np.int16) - expected.astype(np.int16))
    unequal = delta != 0
    pixel_axes = tuple(range(1, delta.ndim))
    unequal_pixels = np.any(unequal, axis=-1) if delta.ndim >= 3 else unequal
    result.update({
        "max_abs_diff": int(delta.max()) if delta.size else 0,
        "mean_abs_diff": float(delta.mean()) if delta.size else 0.0,
        "unequal_pixel_fraction": float(np.mean(unequal_pixels)) if unequal_pixels.size else 0.0,
        "unequal_channel_count": int(np.count_nonzero(unequal)),
        "actual_sha256": hashlib.sha256(actual.tobytes()).hexdigest(),
        "expected_sha256": hashlib.sha256(expected.tobytes()).hexdigest(),
    })
    return result


def run_once(context, reference, output):
    import h5py
    import numpy as np
    from controlled_runtime import capture, physical_mapping, refreshed_observation, replay_start
    from controlled_common import target_body_name

    source, prefix, step = reference["source"], reference["prefix"], reference["decision_step"]
    env, obs, _, _ = replay_start(context, source, prefix, step)
    frames = []
    physical_failures = []
    image_frames = {name: [] for name in IMAGE_NAMES}
    try:
        body, contacts = physical_mapping(env, target_body_name(source))
        with h5py.File(reference["data_file"], "r") as handle:
            controls = handle["actions/full_executed"][:]
            image_steps = handle["truth/image_steps"][:]
            if not np.array_equal(image_steps, np.arange(len(controls) + 1)):
                raise ValueError("Diagnostic reference must retain every image frame")
            for index in range(len(controls) + 1):
                current = capture(env, obs, body, contacts)
                row = {"index": index, "physical": {}, "images": {}}
                for name in PHYSICAL_NAMES:
                    row["physical"][name] = bool(np.array_equal(current[name], handle["truth/" + name][index]))
                saved_controller = handle["truth/controller_json"][index]
                if isinstance(saved_controller, bytes):
                    saved_controller = saved_controller.decode()
                row["physical"]["controller_random_clock"] = current["controller_json"] == saved_controller
                if index > 0:
                    row["physical"]["success"] = bool(env.check_success()) == bool(handle["truth/success"][index - 1])
                    row["physical"]["done"] = bool(env.env.done) == bool(handle["truth/done"][index - 1])
                    row["physical"]["returned_done"] = bool(returned_done) == bool(handle["truth/returned_done"][index - 1])
                row["physical_failures"] = [key for key, value in row["physical"].items() if not value]
                if row["physical_failures"]:
                    physical_failures.append({"index": index, "fields": row["physical_failures"]})
                for name in IMAGE_NAMES:
                    stats = image_stats(current[name], handle["truth/" + name][index])
                    row["images"][name] = stats
                    image_frames[name].append(stats)
                frames.append(row)
                if index < len(controls):
                    obs, _, returned_done, _ = env.step(controls[index].tolist())
                    obs = refreshed_observation(env)
    finally:
        env.close()
    result = {
        "status": "pass" if not physical_failures else "fail",
        "physical_status": "pass" if not physical_failures else "fail",
        "image_status": "measured_only",
        "candidate_id": reference["candidate_id"],
        "state_id": reference["state_id"],
        "source_group": reference["source_group"],
        "reference": evidence(reference["data_file"]),
        "steps": len(controls),
        "physical_failures": physical_failures,
        "frames": frames,
        "controls_sha256": hashlib.sha256(controls.tobytes()).hexdigest(),
        "process_id": os.getpid(),
        "time": time.time(),
    }
    dump(output, result)
    return result


def diagnostic_environment(context, job_id):
    from controlled_consequence import child_environment

    gpu = {"index": "0"}
    env = child_environment(context, gpu)
    env.update({
        "CUDA_VISIBLE_DEVICES": "0",
        "MUJOCO_EGL_DEVICE_ID": "0",
        "CONTROLLED_JOB_ID": job_id,
        "CONTROLLED_JOB_DEADLINE": str(time.time() + 3600),
    })
    return env


def aggregate(plan, context, output_dir):
    root = context["root"]
    identity = plan["parent_identity"]
    known = plan["known_failure"]
    references = [("known_failure", known["reference"], known["repetitions"])]
    for row in plan["normal_references"]:
        path = root / "qa/restoration" / identity["collection_sha256"] / f"{row['source_group']}_reference_{row['candidate_slot']}.json"
        references.append(("normal", str(path), row["repetitions"]))
    results = []
    diagnostic_script = Path(__file__).resolve()
    log_dir = output_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    for label, reference_path, repetitions in references:
        reference_path = Path(reference_path)
        if not reference_path.is_absolute():
            reference_path = root / reference_path
        reference = read(reference_path)
        for repeat in range(repetitions):
            job_id = "image_diagnostic_" + uuid.uuid4().hex
            output = output_dir / f"{label}_{reference['source_group']}_{reference['candidate_id']}_rep{repeat}.json"
            log = log_dir / f"{output.stem}.log"
            subprocess.run(["nvidia-smi"], check=True, stdout=log.open("ab"), stderr=subprocess.STDOUT)
            command = [context["plan"]["paths"]["uv"], "run", "--offline", "--no-project", "--python",
                       context["plan"]["paths"]["simulation_python"], "python", "-B", str(diagnostic_script),
                       "--protocol", context["protocol_path"], "--execution", context["execution_path"],
                       "--data-root", str(root), "--reference", str(reference_path), "--output", str(output)]
            with log.open("ab") as stream:
                completed = subprocess.run(command, env=diagnostic_environment(context, job_id),
                                           stdout=stream, stderr=subprocess.STDOUT)
            if completed.returncode != 0 or not output.exists():
                raise RuntimeError(f"Diagnostic child failed: {output} returncode={completed.returncode}")
            result = read(output)
            result["sample_label"] = label
            result["repeat"] = repeat
            results.append(result)
            dump(output_dir / "progress.json", {"completed": len(results), "total": sum(x[2] for x in references),
                                                 "last": {"label": label, "reference": str(reference_path), "repeat": repeat}})
    summary = {"status": "pass", "plan": plan, "results": results, "time": time.time()}
    dump(output_dir / "summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", required=True)
    parser.add_argument("--execution", required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--reference")
    parser.add_argument("--output")
    parser.add_argument("--batch-plan")
    args = parser.parse_args()
    if args.reference:
        context = load_context(args)
        result = run_once(context, read(args.reference), Path(args.output))
        raise SystemExit(0 if result["status"] == "pass" else 1)
    if args.batch_plan:
        context = load_context(args)
        plan = read(args.batch_plan)
        output_dir = Path(args.data_root) / "qa/image_tolerance_diagnostic_20261117"
        aggregate(plan, context, output_dir)
        return
    parser.error("provide --reference/--output or --batch-plan")


if __name__ == "__main__":
    main()
