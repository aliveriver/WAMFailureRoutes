"""Fresh-environment restoration proof using full independent trajectory comparisons."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid

from controlled_common import digest, dump, evidence, identity, now, read, sha


def compare_replay(context, reference, output):
    import h5py
    import numpy as np
    from controlled_runtime import capture, physical_mapping, replay_start
    source, prefix, step = reference["source"], reference["prefix"], reference["decision_step"]
    env, obs, _, _ = replay_start(context, source, prefix, step)
    comparisons = []
    first_mismatch = None
    try:
        mapping = read(context["root"] / "protocol/assets.json")["task_mapping"][source["task"]]
        body, contacts = physical_mapping(env, mapping["target_body"])
        with h5py.File(reference["data_file"], "r") as handle:
            controls = handle["actions/full_executed"][:]
            if not np.array_equal(handle["truth/image_steps"][:], np.arange(len(controls) + 1)):
                raise ValueError("Restore reference must retain every dual-camera frame")
            for index in range(len(controls) + 1):
                current = capture(env, obs, body, contacts)
                fields = ("sim_state", "proprio", "object_pose", "finger_contacts", "primary_image", "wrist_image")
                values = {name: bool(np.array_equal(current[name], handle["truth/" + name][index])) for name in fields}
                saved_controller = handle["truth/controller_json"][index]
                if isinstance(saved_controller, bytes):
                    saved_controller = saved_controller.decode()
                values["controller_random_clock"] = current["controller_json"] == saved_controller
                if index > 0:
                    values["success"] = bool(env.check_success()) == bool(handle["truth/success"][index - 1])
                    values["done"] = bool(done) == bool(handle["truth/done"][index - 1])
                comparisons.append(values)
                if not all(values.values()) and first_mismatch is None:
                    first_mismatch = {"relative_step": index, "fields": [name for name, value in values.items() if not value]}
                if index < len(controls):
                    obs, _, done, _ = env.step(controls[index].tolist())
            result = {"status": "pass" if first_mismatch is None else "fail", "first_mismatch": first_mismatch,
                      "candidate_id": reference["candidate_id"], "state_id": reference["state_id"],
                      "source_group": reference["source_group"], "reference": evidence(reference["data_file"]),
                      "steps": len(controls), "checks": comparisons, "process_id": os.getpid(),
                      "policy_replay_rule": "execute recorded policy controls; exact dual-camera/proprio equality at every step implies same frozen-policy query input and external seed"}
    finally:
        env.close()
    dump(output, result)
    return result


def run(context, sources, phase="pilot"):
    import numpy as np
    from controlled_runtime import Policy, branch, prefix, replay_start, observation
    from controlled_contracts import seed_for
    root = context["root"]
    directory = root / "qa/restoration" / context["code"]["collection_sha256"]
    directory.mkdir(parents=True, exist_ok=True)
    selected = [row for row in sources["rows"] if row["pilot"] or phase == "full"]
    # The first eight complete branches cover one source from each task. Further
    # source-wise checks run only after their measured budget projection fits.
    ordered = []
    for task in context["plan"]["tasks"]:
        ordered.append(next(row for row in selected if row["task"] == task["name"]))
    ordered += [row for row in selected if row not in ordered]
    policy = Policy(context)
    references = []
    reports = []
    started = time.time()
    try:
        for source in ordered:
            p = prefix(context, policy, source)
            if not p["available_steps"]:
                reports.append({"source_group": source["source_group"], "status": "excluded_no_available_branch"})
                continue
            step = p["available_steps"][0]
            # Repeat one proposal before executing consequences, independent of labels.
            env, obs, _, _ = replay_start(context, source, p, step)
            try:
                seed = seed_for(context["plan"]["sources"]["partition_seed"], source["source_group"], step, 0)
                a = policy.actions(observation(obs), source["task"].replace("_", " "), seed)
                b = policy.actions(observation(obs), source["task"].replace("_", " "), seed)
                deterministic = all(np.array_equal(a[key], b[key]) for key in a)
                dump(directory / (source["source_group"] + "_policy_repeat.json"),
                     {"same_input_same_seed_equal": deterministic, "seed": seed, "time": now()})
                if not deterministic:
                    raise RuntimeError("Frozen model identical-input sampling is nondeterministic")
            finally:
                env.close()
            group_refs = []
            for slot in range(4):
                reference_path = directory / f"{source['source_group']}_reference_{slot}.json"
                if reference_path.exists():
                    reference = read(reference_path)
                    if reference["identity"] != identity(context) or sha(reference["data_file"]) != reference["data_sha256"]:
                        raise ValueError("Restoration reference identity/hash conflict")
                else:
                    reference = branch(context, policy, source, p, step, slot, repeat="restoration_reference")
                    dump(reference_path, reference)
                if not reference["fixed_target_available"]:
                    raise RuntimeError("Restoration reference lacks complete sixteen-step window")
                group_refs.append(reference)
                references.append(reference)
                dump(directory / "references.json", references)
            orders = {"forward": [0, 1, 2, 3], "reverse": [3, 2, 1, 0],
                      "fixed_random": sorted(range(4), key=lambda slot: digest([source["source_group"], "restore", slot]))}
            for order, slots in orders.items():
                for slot in slots:
                    output = directory / f"{source['source_group']}_{order}_{slot}.json"
                    if output.exists():
                        result = read(output)
                        if result["reference"]["sha256"] != sha(group_refs[slot]["data_file"]):
                            raise ValueError("Restoration replay reference hash conflict")
                    else:
                        result = compare_replay(context, group_refs[slot], output)
                    reports.append({"order": order, **{key: result[key] for key in
                                    ("status", "candidate_id", "state_id", "source_group", "steps", "first_mismatch")},
                                    "evidence": evidence(output)})
                    dump(directory / "comparisons.json", reports)
            for slot, reference in enumerate(group_refs):
                request = directory / f"{source['source_group']}_independent_{slot}_request.json"
                output = directory / f"{source['source_group']}_independent_{slot}.json"
                dump(request, reference)
                subprocess.run(["nvidia-smi"], check=True, stdout=policy.log)
                command = [context["plan"]["paths"]["uv"], "run", "--offline", "--no-project", "--python",
                           context["plan"]["paths"]["simulation_python"], "python", "-B", __file__,
                           "--protocol", context["protocol_path"], "--execution", context["execution_path"],
                           "--data-root", str(root), "--reference", str(request), "--output", str(output)]
                if not output.exists():
                    with (output.with_suffix("." + uuid.uuid4().hex + ".log")).open("x") as log:
                        subprocess.run(command, check=True, stdout=log, stderr=subprocess.STDOUT)
                result = read(output)
                if result["reference"]["sha256"] != sha(reference["data_file"]):
                    raise ValueError("Independent process reference hash conflict")
                reports.append({"order": "independent_process", **{key: result[key] for key in
                               ("status", "candidate_id", "state_id", "source_group", "steps", "first_mismatch")},
                                "evidence": evidence(output)})
                dump(directory / "comparisons.json", reports)
            dump(directory / "references.json", references)
            dump(directory / "comparisons.json", reports)
            if any(r["status"] == "fail" for r in reports):
                raise RuntimeError("Fresh environment replay failed restoration comparison")
            if len(references) == 8:
                elapsed = time.time() - started
                total_bytes = sum(Path(r["data_file"]).stat().st_size for r in references)
                seconds_per = sum(r["seconds"] for r in references) / 8
                estimate = {"complete_measured_branches": 8, "reference_seconds": sum(r["seconds"] for r in references),
                            "restore_wall_seconds": elapsed, "reference_bytes": total_bytes,
                            "seconds_per_branch": seconds_per, "bytes_per_branch": total_bytes / 8,
                            "estimated_remaining_restore_seconds": elapsed * (len(selected) / 2 - 1),
                            "estimated_remaining_pilot_seconds": seconds_per * 256,
                            "estimated_remaining_full_seconds": seconds_per * 1280,
                            "estimated_raw_full_bytes": total_bytes / 8 * 1280,
                            "method": "eight complete full-policy branches, restoration repeats separately counted"}
                dump(root / "qa/timing_probe.json", estimate)
                from controlled_common import resource_summary
                summary = resource_summary(context)
                cap_remaining = (context["execution"]["gpu_hour_caps"]["restore_and_pilot"] -
                                 summary["budgets"]["restore_and_pilot"]["used_hours"]) * 3600 - elapsed
                if estimate["estimated_remaining_restore_seconds"] + estimate["estimated_remaining_pilot_seconds"] > cap_remaining:
                    dump(root / "qa/restoration.json", {"status": "incomplete_budget_projection", "identity": identity(context),
                         "verified_source_groups": 2, "required_source_groups": len(selected),
                         "complete_reference_branches": 8, "comparisons": reports, "estimate": estimate})
                    return
        dump(root / "qa/restoration.json", {"status": "pass", "identity": identity(context),
             "verified_source_groups": len(selected), "complete_reference_branches": len(references),
             "verified_source_group_ids": [row["source_group"] for row in selected],
             "method": "fresh_environment_each_branch", "comparisons": reports,
             "snapshot_optimization": "unused", "time": now()})
        dump(directory / "stage_result.json", read(root / "qa/restoration.json"))
    except Exception as error:
        dump(root / "qa/restoration.json", {"status": "fail", "identity": identity(context),
             "complete_reference_branches": len(references), "comparisons": reports,
             "references": references, "error": repr(error), "time": now()})
        raise
    finally:
        policy.close()


def main():
    from controlled_common import load_context
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", required=True)
    parser.add_argument("--execution", required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--reference", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    result = compare_replay(load_context(args), read(args.reference), args.output)
    if result["status"] != "pass":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
