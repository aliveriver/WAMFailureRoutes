"""Stage-1 driver: run the pre-registered sequence, checkpointing each step.

Steps:
  stage1a   M[:2] + S[:2], r=0 rerun + r=1 + r=2
  stage1b   M[:8] + F[:4] + S[:8], r=1..3
  stage1m   the final configuration's remaining columns

Each step writes a checkpoint when it finishes; re-running skips completed cells
because repeated_continuation.py checks for the output file before writing.

Usage (server, from the stage1 directory):
  python driver.py --step stage1a
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = Path("/home/duankaidi/expierence/WAMFailureRoutes")
DATA_ROOT = "/home/Data3/duankaidi/WAMFailureRoutes/libero_spatial_action_consequence_20261116"  # symlink; the loader resolves it
PLAN = str(REPO / "plans/libero_spatial_action_consequence_20261116.json")
EXECUTION = str(REPO / "plans/libero_spatial_action_consequence_20261116.execution.extension.json")
MANIFEST = str(HERE.parent / "stage0/candidates.json")
PROTOCOL = json.loads((HERE / "protocol.json").read_text(encoding="utf-8"))


def state_list(layers):
    out = []
    for layer, count in layers.items():
        out.extend(PROTOCOL["order"][layer][:count])
    return sorted(set(out))


def gpu_check():
    """Refuse to start unless exactly one 4090 is free of compute apps."""
    query = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,uuid,name,memory.used,utilization.gpu",
         "--format=csv,noheader,nounits"], text=True)
    apps = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_memory",
         "--format=csv,noheader,nounits"], text=True)
    busy = {line.split(",")[0].strip() for line in apps.splitlines() if line.strip()}
    free = []
    for line in query.splitlines():
        index, uuid, name, used, util = [s.strip() for s in line.split(",")]
        if uuid not in busy and "4090" in name and float(util) == 0 and float(used) < 512:
            free.append({"index": index, "uuid": uuid})
    return free


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--step", required=True,
                        choices=("stage1a", "stage1b", "stage1m", "probe"))
    parser.add_argument("--r", type=int, default=None)
    parser.add_argument("--layers", default=None, help="override, e.g. M:2,S:2")
    parser.add_argument("--no-gpu-check", action="store_true")
    args = parser.parse_args()

    free = gpu_check()
    if not free and not args.no_gpu_check:
        record = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "step": args.step,
                  "gpus_free": [], "action": "wait"}
        with (HERE / "gpu_wait.jsonl").open("a") as handle:
            handle.write(json.dumps(record) + "\n")
        print("no free 4090; wrote wait record")
        return 2
    index = free[0]["index"] if free else "0"
    print(f"using GPU {index} ({free[0]['uuid'] if free else 'forced'})")

    if args.layers:
        layers = {k: int(v) for k, v in (part.split(":") for part in args.layers.split(","))}
    elif args.step == "stage1a":
        layers = {"M": 2, "S": 2}
    elif args.step == "stage1b":
        layers = {"M": 8, "F": 4, "S": 8}
    else:
        layers = {"M": 30, "F": 8, "S": 32}
    states = state_list(layers)
    states_file = HERE / f"states_{args.step}.json"
    states_file.write_text(json.dumps(states))

    repetitions = [args.r] if args.r else ([3] if args.step == "probe"
                                           else ([0, 1, 2] if args.step == "stage1a"
                                                 else sorted({1, 2, 3} if args.step == "stage1b"
                                                             else set(range(1, 9)))))
    environment = dict(os.environ)
    environment.update({
        "CUDA_VISIBLE_DEVICES": str(index),
        "MUJOCO_EGL_DEVICE_ID": str(index),
        "CONTROLLED_JOB_ID": f"headroom_{args.step}",
        "CONTROLLED_JOB_DEADLINE": str(time.time() + 6 * 3600),
        "PYTHONPATH": f"{REPO}:{HERE}",
        "PYTHONIOENCODING": "utf-8",
    })
    started = time.time()
    log = []
    for repetition in repetitions:
        if repetition == 0:
            r_arg = "0"
            command = [sys.executable, "-B", str(HERE / "rerun_r0.py"),
                       "--plan", PLAN, "--execution", EXECUTION, "--data-root", DATA_ROOT,
                       "--out", str(HERE), "--states", str(states_file),
                       "--manifest", MANIFEST]
        else:
            command = [sys.executable, "-B", str(HERE / "repeated_continuation.py"),
                       "--plan", PLAN, "--execution", EXECUTION, "--data-root", DATA_ROOT,
                       "--out", str(HERE), "--states", str(states_file),
                       "--r", str(repetition), "--manifest", MANIFEST]
        print("running:", " ".join(command))
        result = subprocess.run(command, env=environment, capture_output=True, text=True)
        entry = {"step": args.step, "r": repetition, "returncode": result.returncode,
                 "seconds": time.time() - started, "tail": result.stdout[-4000:],
                 "stderr_tail": result.stderr[-4000:]}
        log.append(entry)
        print(json.dumps({k: entry[k] for k in ("r", "returncode", "seconds")}))
        if result.returncode != 0:
            print(result.stderr[-3000:])
            break
    (HERE / f"driver_{args.step}.json").write_text(json.dumps(log, indent=1))
    print("done", args.step, "in", round(time.time() - started, 1), "s")


if __name__ == "__main__":
    main()
