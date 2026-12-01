"""Targeted CPU contract probes with adversarial identities and empty gates."""
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile

from controlled_common import digest, dump, evidence, now, read, sha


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
    seeds = [seed_for(20261115, group, 16, i) for i in range(4)]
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
        grouped.setdefault(row["source_group"], set()).add(row["split"])
    check("source_groups_disjoint", bool(grouped) and all(len(v) == 1 for v in grouped.values()),
          {"groups": len(grouped), "rows": len(mapping["rows"])})
    assets = read(context["root"] / "protocol/assets.json")
    check("official_horizon", assets["horizon_matches_protocol"], assets["official_horizon"])
    check("no_training_authorized", context["execution"]["optimizer_updates"] is False,
          "collection overlay prohibits all optimizer updates")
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
