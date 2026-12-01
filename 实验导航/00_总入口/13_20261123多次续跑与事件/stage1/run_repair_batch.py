"""Run exactly the frozen repair cells using the historical continuation code.

Run on the simulation host only, after independent CUDA/EGL physical UUID
verification. The initial plan must be a fresh, exact 600-cell inventory.
"""
import argparse
import hashlib
import json
import os
import random
import shutil
import signal
import subprocess
import time
from pathlib import Path

import h5py
import numpy as np

from missing_cells import scan

HERE = Path(__file__).resolve().parent
GIB = 2**30
CAP_SECONDS = 8 * 3600


def gpu_preflight(index, uuid, min_free_mib=10_000):
    if any(os.environ.get(key) != str(index) for key in ("CUDA_VISIBLE_DEVICES", "MUJOCO_EGL_DEVICE_ID")):
        raise ValueError("explicit CUDA/EGL device selection must match the verified index")
    snapshot = subprocess.check_output(["nvidia-smi"], text=True)
    query = subprocess.check_output(["nvidia-smi", "-i", str(index),
        "--query-gpu=name,uuid,memory.free,memory.used", "--format=csv,noheader"], text=True).strip()
    name, actual_uuid, free_mib, used_mib = (part.strip() for part in query.split(","))
    if "4090" not in name or actual_uuid != uuid:
        raise ValueError("selected card does not match the verified RTX 4090 UUID")
    if float(free_mib.split()[0]) < min_free_mib:
        raise ValueError(f"selected card has only {free_mib} free; need >= {min_free_mib} MiB")
    apps = subprocess.check_output(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,process_name,used_memory",
                                     "--format=csv,noheader"], text=True)
    occupants = [line for line in apps.splitlines() if line.split(",")[0].strip() == uuid]
    return {"snapshot": snapshot, "name": name, "uuid": actual_uuid,
            "memory_free": free_mib, "memory_used": used_mib,
            "shared": bool(occupants), "occupants": occupants,
            "min_free_mib": min_free_mib}


def check_output(path, reference, cell, sha):
    sidecar = json.loads(path.with_suffix(".json").read_bytes())
    with h5py.File(path, "r") as actual, h5py.File(reference, "r") as baseline:
        metadata = json.loads(actual.attrs["metadata"])
        state, slot, rep = cell
        if (metadata["state_id"], metadata["candidate_slot"], metadata["repetition"]) != cell:
            raise ValueError(f"recorded identity mismatch: {cell}")
        if any(sidecar[key] != value for key, value in metadata.items()) or sidecar["data_sha256"] != sha(path):
            raise ValueError(f"sidecar or data SHA256 mismatch: {cell}")
        if metadata["termination"] != "horizon" or metadata["steps"] != 220 - metadata["decision_step"]:
            raise ValueError(f"unexpected termination: {cell}")
        for key in ("sim_state", "proprio", "object_pose", "finger_contacts", "controller_json", "success"):
            stop = 16 if key == "success" else 17
            if not np.array_equal(actual[f"truth/{key}"][:stop], baseline[f"truth/{key}"][:stop]):
                raise ValueError(f"historical within-block mismatch in {key}: {state}, {slot}, {rep}")
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--gpu-index", required=True, type=int)
    parser.add_argument("--gpu-uuid", required=True)
    parser.add_argument("--device-mapping-evidence", required=True, type=Path)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_bytes())
    protocol, final = HERE / "protocol.json", HERE / "protocol_final.json"
    if args.plan.name == "missing_cells.json" and plan.get("repair_plan_matches") and plan.get("missing_cells") == 600:
        audit = plan
    else:
        audit = scan(HERE, protocol, final)
    if not audit["repair_plan_matches"] or plan["missing"] != audit["missing"]:
        raise SystemExit("live inventory must exactly match the original repair plan")
    if not args.device_mapping_evidence.stat().st_size:
        raise SystemExit("CUDA/EGL physical UUID evidence is required")

    from repeated_continuation import C, REPO, run_one, runtime, used_bytes
    from controlled_common import dump, lock, sha

    project = HERE.parents[1]
    runs = HERE / "runs"
    storage_peak = 600 * max(path.stat().st_size for path in runs.rglob("*.hdf5")) * 2
    if used_bytes([project]) + storage_peak > 256 * GIB or shutil.disk_usage(project).free - storage_peak < 30 * GIB:
        raise SystemExit("repair storage preflight refused the measured projection")
    checkpoint_path = HERE / "repair_checkpoint.json"
    with lock(HERE / "repair_execution.lock"):
        if checkpoint_path.exists():
            raise SystemExit("existing repair checkpoint requires manual review; will not overwrite")
        context = C.build_context()
        manifest = json.loads((HERE.parent / "stage0/candidates.json").read_bytes())
        rows = {(row["state_id"], row["slot"]): row for row in manifest}
        cells = [tuple(cell) for cell in audit["missing"]]
        references = {}
        for state, slot in sorted({cell[:2] for cell in cells}):
            row = rows[state, slot]
            for path in (runs / state / "r4").glob("*.hdf5"):
                with h5py.File(path, "r") as handle:
                    if json.loads(handle.attrs["metadata"])["candidate_slot"] == slot:
                        references[state, slot] = path
                        break
            if (state, slot) not in references or not (HERE / "inputs" / f"{row['candidate_id']}.npz").is_file():
                raise SystemExit(f"missing historical prefix comparison or block input: {state}, {slot}")
        checkpoint = {"status": "starting", "gpu_uuid": args.gpu_uuid,
                      "gpu_preflight": gpu_preflight(args.gpu_index, args.gpu_uuid),
                      "device_evidence_sha256": sha(args.device_mapping_evidence),
                      "code_sha256": {path.name: sha(path) for path in (HERE / "repeated_continuation.py",
                                         REPO / "controlled_runtime.py", REPO / "controlled_common.py")},
                      "started_at": time.time(), "completed": []}
        dump(checkpoint_path, checkpoint)
        started = time.monotonic()
        policy, verified = None, {}

        def deadline(_signum, _frame):
            raise TimeoutError("8-hour repair budget exhausted")

        signal.signal(signal.SIGALRM, deadline)
        signal.alarm(CAP_SECONDS)
        try:
            os.environ["CONTROLLED_JOB_ID"] = "headroom_stage1_repair_20261125"
            policy = runtime.Policy(context)
            for cell in sorted(cells, key=lambda item: (item[2], item[0], item[1])):
                state, slot, rep = cell
                entry = run_one(context, policy, rows[state, slot], rep, HERE)
                if entry["skipped"]:
                    raise ValueError(f"unexpected existing cell: {cell}")
                metadata = check_output(Path(entry["path"]), references[state, slot], cell, sha)
                verified[cell] = metadata
                checkpoint["completed"].append({"cell": cell, **entry})
                checkpoint["seconds"] = time.monotonic() - started
                dump(checkpoint_path, checkpoint)
            after = scan(HERE, protocol, final)
            if after["unique_cells"] != after["expected_cells"] or any(after[key] for key in
                ("missing", "extra", "partial_files", "duplicate_keys", "parse_errors")):
                raise ValueError("post-collection frozen grid is not complete")
            rng = random.Random(195)
            seed_checks = []
            for state in rng.sample(sorted({cell[0] for cell in cells}), 3):
                cell = rng.choice(sorted(cell for cell in cells if cell[0] == state))
                meta = verified[cell]
                bare = [20261116, meta["source_group"], [meta["decision_step"], meta["decision_step"] + 16, "rep", cell[2]]]
                expected_seed = int(hashlib.sha256(json.dumps(bare, separators=(",", ":")).encode()).hexdigest()[:8], 16)
                seed_checks.append({"cell": cell, "expected": expected_seed, "observed": meta["seed"],
                                    "matches": expected_seed == meta["seed"]})
            dump(HERE / "repair_seed_check.json", {"sampling_seed": 195, "checks": seed_checks})
            if not all(check["matches"] for check in seed_checks):
                raise ValueError("seed acceptance check failed")
            checkpoint["status"] = "complete"
        except BaseException as exc:
            checkpoint.update(status="blocked", error=repr(exc))
            raise
        finally:
            signal.alarm(0)
            checkpoint["seconds"] = time.monotonic() - started
            checkpoint["ended_at"] = time.time()
            dump(checkpoint_path, checkpoint)
            if policy is not None:
                policy.close()


if __name__ == "__main__":
    main()
