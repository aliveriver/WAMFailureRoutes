"""Pipeline smoke test with synthetic run files (no GPU, no simulator).

Writes a throw-away tree that follows the exact field contract of
repeated_continuation.py, then runs run_analysis.py and gate.py on it.  The
purpose is to prove the analysis pipeline works end to end before any real
r>=1 data exists; the numbers it produces are synthetic and must never be
reported as measurements.

  python smoke_pipeline.py --work .smoke
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
MANIFEST = REPO / ("outputs/libero_spatial_action_consequence_20261116/revision_20261118/"
                   "delivery_20261119/final_audit/candidates.json")
HEIGHTS = HERE.parent / "stage0/events/initial_heights.json"
EVENTS_CSV = HERE.parent / "stage0/events/events_r0.csv"


def write_run(path, meta, k_success_slots, k_prior, rng, steps=60):
    """Synthesize a physically consistent trace: contact -> lift -> hold -> release."""
    path.parent.mkdir(parents=True, exist_ok=True)
    contacts = np.zeros((steps + 1, 2), dtype=bool)
    pose = np.zeros((steps + 1, 7))
    command = -np.ones(steps)
    z0 = k_prior["z0"]
    if k_success_slots:
        contacts[5:45, :] = True
        pose[5:45, 2] = z0 + np.linspace(0, 0.12, 40)
        pose[45:, 2] = z0 + 0.02
        command[4:40] = 1.0
    else:
        contacts[5:12, :] = True
        pose[5:12, 2] = z0 + np.linspace(0, 0.01, 7)
        pose[12:, 2] = z0
        command[4:9] = 1.0
    pose[:, 0], pose[:, 1] = 0.1, 0.2
    pose[:, 3] = 1.0
    success = np.zeros(steps, dtype=bool)
    if k_success_slots:
        success[40:] = True
    meta["terminal_success"] = bool(success.any())
    meta["steps"] = steps
    meta["decision_step"] = k_prior["decision_step"]
    meta["source_group"] = k_prior["source_group"]
    meta["partition"] = k_prior["partition"]
    meta["task"] = k_prior["task"]
    meta["candidate_slot"] = k_prior["slot"]
    meta["repetition"] = k_prior["repetition"]
    meta["state_id"] = k_prior["state_id"]
    meta["termination"] = "horizon"
    with h5py.File(path, "x") as handle:
        handle.attrs["metadata"] = json.dumps(meta)
        actions = handle.create_group("actions")
        actions.create_dataset("executed_actions", data=rng.normal(size=(16, 7)))
        actions.create_dataset("full_executed", data=rng.normal(size=(steps, 7)))
        truth = handle.create_group("truth")
        truth.create_dataset("finger_contacts", data=contacts)
        truth.create_dataset("object_pose", data=pose)
        truth.create_dataset("proprio", data=np.c_[np.zeros(steps + 1), np.zeros(steps + 1),
                                                  pose[:, :3], pose[:, 3:7]])
        truth.create_dataset("sim_state", data=rng.normal(size=(steps + 1, 92)))
        truth.create_dataset("success", data=success)
        truth.create_dataset("done", data=np.zeros(steps, dtype=bool))
        truth.create_dataset("returned_done", data=success.copy())
        string = h5py.string_dtype("utf-8")
        truth.create_dataset("controller_json", data=np.array([json.dumps({"t": i})
                                                               for i in range(steps + 1)], dtype=string))
        truth.create_dataset("image_steps", data=np.array([0]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--work", default=".smoke")
    args = parser.parse_args()
    work = Path(args.work).resolve()
    if work.exists():
        import shutil
        shutil.rmtree(work)
    (work / "runs").mkdir(parents=True)

    heights = json.loads(HEIGHTS.read_text())["heights"]
    index = json.loads(MANIFEST.read_text())
    by_state = {}
    for row in index:
        by_state.setdefault(row["state_id"], []).append(row)
    rng = np.random.default_rng(195)

    protocol = json.loads((HERE / "protocol.json").read_text())
    states = protocol["order"]["M"][:12]
    written = 0
    for state_id in states:
        rows = sorted(by_state[state_id], key=lambda r: r["slot"])
        success_slots = {r["slot"] for r in rows if r["success"]}
        for r in range(1, 5):
            for row in rows:
                meta = {}
                write_run(work / "runs" / state_id / f"r{r}" /
                          f"{row['candidate_id']}_rep{r}.hdf5", meta,
                          row["slot"] in success_slots,
                          {"z0": heights[row["source_group"]],
                           "decision_step": row["decision_step"],
                           "source_group": row["source_group"],
                           "partition": row["partition"], "task": row["task"],
                           "slot": row["slot"], "repetition": r, "state_id": state_id},
                          rng)
                written += 1
    print("wrote", written, "synthetic runs")

    python = sys.executable
    commands = [
        [python, str(HERE / "run_analysis.py"), "--root", str(work),
         "--protocol", str(HERE / "protocol.json"), "--manifest", str(MANIFEST),
         "--heights", str(HEIGHTS), "--inblock", str(EVENTS_CSV),
         "--out", str(work / "results.json")],
    ]
    for command in commands:
        result = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace")
        print("$", " ".join(command[-3:]), "->", result.returncode)
        if result.returncode != 0:
            print(result.stdout[-3000:])
            print(result.stderr[-3000:])
            raise SystemExit(1)
        print(result.stdout[-1500:])
    gate = subprocess.run([python, str(HERE / "gate.py"), "--root", str(work),
                           "--protocol", str(HERE / "protocol.json"),
                           "--manifest", str(MANIFEST), "--heights", str(HEIGHTS),
                           "--results", str(work / "results.json")],
                          capture_output=True, text=True, encoding="utf-8", errors="replace")
    print("gate returncode", gate.returncode)
    print(gate.stdout[-2500:])
    if gate.returncode != 0:
        print(gate.stderr[-3000:])
        raise SystemExit(1)
    results = json.loads((work / "results.json").read_text())
    print("M layer keys:", sorted(results["M"]))
    print("buckets:", sorted(results["M"]["buckets"]))
    print("inblock:", results["M"]["inblock_validity"])
    print("SMOKE OK - synthetic numbers, not measurements")


if __name__ == "__main__":
    main()


