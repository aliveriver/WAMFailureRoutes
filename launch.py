"""Launch one owned, guarded process, keeping both PID and durable log handles."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from common import LEGACY, ROOT, STORE, dump, log


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--gpu", default="none")
    p.add_argument("command", nargs=argparse.REMAINDER)
    args = p.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        p.error("Command is required")
    handle = STORE / (args.name + ".process.json")
    if handle.exists():
        state = json.loads(handle.read_text())
        proc = Path("/proc") / str(state["pid"])
        if proc.exists() and (proc / "stat").read_text().split()[2] != "Z":
            raise RuntimeError("Named process still exists; inspect it before restarting")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="4",
               OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="2", PYTHONUNBUFFERED="1",
               HF_HUB_OFFLINE="1", HF_HOME=str(STORE / ".cache/huggingface"),
               UV_CACHE_DIR=str(STORE / ".cache/uv"), TOKENIZERS_PARALLELISM="false")
    if args.gpu != "none":
        # The guard also reruns nvidia-smi immediately before selecting and binding one card.
        subprocess.run(["nvidia-smi"], check=True)
    argv = [
        str(ROOT / ".venv/bin/python"), str(LEGACY / "scripts/guard.py"),
        "--gpu", args.gpu, "--root", str(STORE),
        "--budget-file", str(ROOT / "storage.json"),
        "--record", str(STORE / (args.name + ".guard.json")), "--",
        str(ROOT / ".venv/bin/python"), *command,
    ]
    out = STORE / (args.name + ".log")
    with out.open("ab", buffering=0) as stream:
        process = subprocess.Popen(argv, cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                                   stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
    state = {"pid": process.pid, "command": argv, "log": str(out)}
    dump(handle, state)
    log("launched", name=args.name, **state)


if __name__ == "__main__":
    main()
