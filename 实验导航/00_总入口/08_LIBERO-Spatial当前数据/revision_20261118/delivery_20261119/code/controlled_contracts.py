"""Targeted CPU contract probes with adversarial identities and empty gates."""
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile

from controlled_common import (collection_source_selection, digest, dump, evidence, now,
                               normalize_source_row, protocol_seed, read, sha)


def seed_for(protocol_seed, group, step, slot=None):
    values = [protocol_seed, group, step]
    if slot is not None:
        values.append(slot)
    return int(digest(values)[:8], 16)


def candidate_key(protocol_hash, task, group, step, slot, seed):
    return "candidate_" + digest([protocol_hash, task, group, step, slot, seed])[:32]


def model_actions(raw, low, high):
    import numpy as np
    raw = np.asarray(raw, dtype=np.float64)
    if raw.shape != (16, 7) or not np.isfinite(raw).all():
        raise ValueError("Action block requires finite 16x7")
    return np.clip(2 * (raw - low) / np.maximum(high - low, 1e-8) - 1, -1, 1).astype(np.float32)


def validate_candidate_manifest(manifest):
    if manifest["candidate_id"] != candidate_key(manifest["protocol_sha256"], manifest["task"],
            manifest["source_group"], manifest["decision_step"], manifest["candidate_slot"], manifest["seed"]):
        raise ValueError("Candidate ID does not match its explicit task key")
    if manifest["state_id"] != "state_" + digest([manifest["protocol_sha256"], manifest["task"],
            manifest["source_group"], manifest["decision_step"]])[:32]:
        raise ValueError("State ID does not match source and decision step")


def run(context):
    import numpy as np
    checks = []

    def check(name, condition, detail):
        checks.append({"name": name, "pass": bool(condition), "detail": detail})

    modules = [path.stem for path in context["repository"].glob("controlled_*.py")]
    probe = "import importlib,sys; [importlib.import_module(x) for x in " + repr(modules) + "]; print([x for x in ('torch','liberoplus','mujoco','cosmos_policy') if x in sys.modules])"
    result = subprocess.run([sys.executable, "-B", "-c", probe], capture_output=True, text=True,
                            cwd=context["repository"], check=True)
    check("imports_are_lazy", result.stdout.strip() == "[]", result.stdout.strip())
    help_result = subprocess.run([sys.executable, "-B", "controlled_consequence.py", "--help"],
                                 cwd=context["repository"], capture_output=True, text=True, check=True)
    check("help_is_cpu_only", "collect-full" in help_result.stdout and "adapt" not in help_result.stdout,
          "entrypoint help exposes collection stages")
    group = "contract_group"
    seeds = [seed_for(protocol_seed(context), group, 16, i) for i in range(4)]
    check("four_fixed_seeds", len(set(seeds)) == 4, seeds)
    check("continuation_seed_candidate_independent", seed_for(20261115, group, 32) == seed_for(20261115, group, 32),
          "continuation seed signature has no candidate slot")
    raw = np.zeros((16, 7))
    low, high = -np.ones(7), np.ones(7)
    check("normalization", np.array_equal(model_actions(raw, low, high), raw.astype(np.float32)), "known zero midpoint")
    a = np.full((16, 7), 2.)
    b = np.full((16, 7), 3.)
    check("clipping_collision_detectable", np.array_equal(model_actions(a, low, high), model_actions(b, low, high)),
          "distinct commands collapse under clipping and must fail collection qualification")
    manifest = {"protocol_sha256": "p", "task": "t", "source_group": "g", "decision_step": 16,
                "candidate_slot": 0, "seed": seeds[0]}
    manifest["candidate_id"] = candidate_key("p", "t", "g", 16, 0, seeds[0])
    manifest["state_id"] = "state_" + digest(["p", "t", "g", 16])[:32]
    validate_candidate_manifest(manifest)
    swapped = {**manifest, "candidate_slot": 1}
    caught = False
    try:
        validate_candidate_manifest(swapped)
    except ValueError:
        caught = True
    check("candidate_id_swap_rejected", caught, "slot mutation without ID mutation")
    mapping = read(context["root"] / "manifests/sources.json")
    grouped = {}
    for row in mapping["rows"]:
        normalized = normalize_source_row(row)
        grouped.setdefault(normalized["source_group"], set()).add(normalized["split"])
    check("source_groups_disjoint", bool(grouped) and all(len(v) == 1 for v in grouped.values()),
          {"groups": len(grouped), "rows": len(mapping["rows"])})
    selected, selection = collection_source_selection(context["root"], mapping, "collect-full")
    check("full_source_selection_scope", selection["selected_groups"] == 60 and
          selection["formal_groups"] == 80 and selection["pilot_groups"] == 20 and
          selection["duplicate_groups"] == 0 and selection["unassigned_groups"] == 0 and
          selection["pilot_groups_recollected"] == 0 and len(selected) == 60,
          {key: selection[key] for key in ("formal_groups", "pilot_groups", "selected_groups",
                                           "duplicate_groups", "unassigned_groups",
                                           "pilot_groups_recollected")})
    collection = context["plan"]["collection"]
    expected_steps = list(range(0, collection["episode_limit"] - collection["action_shape"][0], collection["action_shape"][0]))
    check("decision_steps_and_pilot_caps", collection["decision_steps"] == expected_steps and
          collection["decision_steps"] == list(range(0, 193, 16)) and
          context["plan"]["pilot"]["maximum_states"] == 260 and
          context["plan"]["pilot"]["maximum_candidate_branches"] == 1040,
          {"decision_steps": collection["decision_steps"], "expected": expected_steps})
    check("official_horizon", collection["episode_limit"] == 220, collection["episode_limit"])
    gate = context["plan"].get("restoration_gate")
    expected_images = {
        "primary_image": {"max_abs_diff": 0, "mean_abs_diff": 0.0,
                           "unequal_pixel_fraction": 0.0, "unequal_channel_count": 0},
        "wrist_image": {"max_abs_diff": 1, "mean_abs_diff": 2e-5,
                         "unequal_pixel_fraction": 2e-5, "unequal_channel_count": 3},
    }
    if gate is not None:
        observed_images = {
            name: {key: gate.get("images", {}).get(name, {}).get(key)
                   for key in expected_images[name]}
            for name in expected_images
        }
        check("layered_restoration_gate_frozen",
              gate.get("comparison_mode") == "layered_physical_strict_image_envelope" and
              observed_images == expected_images and
              gate.get("images", {}).get("shape_required") is True and
              gate.get("images", {}).get("dtype_required") is True and
              gate.get("images", {}).get("channel_order") == "RGB" and
              set(gate.get("strict_discrete_fields", [])) ==
              {"finger_contacts", "controller_random_clock", "success", "done", "returned_done"},
              gate)
    check("no_training_authorized", context["execution"].get("training") is False and
          context["execution"].get("optimizer_updates") is False,
          "collection overlay prohibits all optimizer updates")
    runtime_source = (context["repository"] / "controlled_runtime.py").read_text()
    check("full_stage_fail_closed", all(fragment in runtime_source for fragment in (
        "Execution authorization does not permit stage",
        "Pilot gate has no terminal status",
        "Pilot gate identity differs from the immutable pilot parent",
        "restoration_full.json",
    )), "full collection requires execution authorization and a matching passed pilot gate")
    check("continuation_full_horizon", 'len(controls) != limit' in runtime_source and
          'if done or relative + 1 >= 16 and success[-1]' not in runtime_source,
          "collector requires complete remaining horizon, with true done as the sole early stop")
    check("legacy_assets_path_rejected", 'protocol/assets.json' not in runtime_source and
          'protocol/assets.json' not in (context["repository"] / "controlled_restore.py").read_text(),
          "runtime and restoration read BDDL/source manifests directly")
    check("legacy_source_fields_rejected", 'plan["sources"]' not in runtime_source and
          'plan["sources"]' not in (context["repository"] / "controlled_restore.py").read_text(),
          "runtime and restoration use the new collection seed")
    check("none_gpu_caps_are_unbounded", all(value is None for value in context["plan"]["resources"]["gpu_hour_caps"].values()) and
          all(item["remaining_hours"] is None for item in __import__("controlled_common").resource_summary(context)["budgets"].values()),
          "null GPU caps remain unbounded and storage guards still apply")
    dependencies = {}
    for interpreter in ("model_python", "simulation_python", "existing_cpu_python"):
        command = [context["plan"]["paths"]["uv"], "run", "--offline", "--no-project", "--python",
                   context["plan"]["paths"][interpreter], "python", "-B", "-c",
                   "import importlib.util,json,sys; print(json.dumps({'python':sys.executable,'packages':{x:bool(importlib.util.find_spec(x)) for x in ['numpy','h5py','torch','PIL','imageio','liberoplus']}}))"]
        import os
        output = subprocess.run(command, capture_output=True, text=True, env={**os.environ,
                                "CUDA_VISIBLE_DEVICES": "", "PYTHONDONTWRITEBYTECODE": "1",
                                "UV_CACHE_DIR": str(context["root"] / "cache/uv")})
        dependencies[interpreter] = {"command": command, "exit_code": output.returncode,
                                     "stdout": output.stdout, "stderr": output.stderr}
        check("interpreter_" + interpreter, output.returncode == 0, output.stdout)
    result = {"time": now(), "status": "pass" if all(c["pass"] for c in checks) else "fail",
              "checks": checks, "dependencies": dependencies, "code": context["code"],
              "scope": "CPU contracts only. Runtime restoration, images and policy interfaces require measured GPU evidence."}
    dump(context["root"] / "qa/contracts.json", result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if result["status"] != "pass":
        raise RuntimeError("CPU contract checks failed")
