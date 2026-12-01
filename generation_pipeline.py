"""Serial single-GPU execution with a fresh nvidia-smi check per child."""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import time

import yaml

REPO = Path(__file__).resolve().parent
CFG = yaml.safe_load((REPO / "generation_protocol.yaml").read_text())
ROOT = Path(CFG["output_root"])
UV = "/home/duankaidi/.local/bin/uv"
PYTHON = "/home/duankaidi/expierence/CureWM/.venv-model/bin/python"


def status(**values):
    value = dict(pid=os.getpid(), updated_at=time.time(), **values)
    temporary = ROOT / "pipeline_status.tmp"
    temporary.write_text(json.dumps(value, indent=2))
    temporary.replace(ROOT / "pipeline_status.json")


def available():
    subprocess.run(["nvidia-smi"], check=True)
    gpu_text = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,uuid,memory.used,utilization.gpu",
         "--format=csv,noheader,nounits"], text=True)
    process_text = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader,nounits"], text=True)
    occupied = {row[0] for row in csv.reader(process_text.splitlines(), skipinitialspace=True)}
    return [row[0] for row in csv.reader(gpu_text.splitlines(), skipinitialspace=True)
            if row[1] not in occupied and int(row[2]) <= 100 and int(row[3]) <= 2]


def run_gpu(label, command):
    started = time.monotonic()
    while True:
        devices = available()
        if devices:
            break
        status(stage="waiting_for_GPU", next=label, waiting_seconds=time.monotonic()-started)
        if time.monotonic() - started > 6 * 3600:
            raise RuntimeError("No idle GPU within six-hour resource wait")
        time.sleep(30)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=devices[0], OMP_NUM_THREADS="4",
               OPENBLAS_NUM_THREADS="1", CUBLAS_WORKSPACE_CONFIG=":4096:8",
               HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false", PYTHONUNBUFFERED="1")
    log_path = ROOT / (label + ".log")
    with log_path.open("a", buffering=1) as log:
        subprocess.run(["nvidia-smi"], check=True, stdout=log, stderr=subprocess.STDOUT)
        child = subprocess.Popen([UV, "run", "--no-project", "--python", PYTHON, *command],
                                 cwd=REPO, env=env, stdout=log, stderr=subprocess.STDOUT)
        status(stage="running", job=label, child_pid=child.pid, device=devices[0], log=str(log_path))
        result = child.wait()
    if result:
        raise RuntimeError(f"{label} exited {result}, inspect {log_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("train", "evaluate", "all"))
    args = parser.parse_args()
    try:
        if args.stage in ("train", "all"):
            for condition in CFG["conditions"]:
                for seed in CFG["training"]["seeds"]:
                    name = condition["name"]
                    result = ROOT / "runs" / name / str(seed) / "status.json"
                    if result.exists():
                        saved = json.loads(result.read_text())
                        if saved["status"] == "completed" and saved["step"] == CFG["training"]["updates"]:
                            continue
                    run_gpu(f"train_{name}_{seed}",
                            ["generation_train.py", "train", "--name", name, "--seed", str(seed)])
            status(stage="generator_training_complete", completed_runs=12)
        if args.stage in ("evaluate", "all"):
            run_gpu("evaluation", ["generation_evaluate.py", "all"])
            subprocess.run([UV, "run", "--no-project", "--python", PYTHON,
                            "generation_verify.py", "recompute"], cwd=REPO, check=True)
            subprocess.run([UV, "run", "--no-project", "--python", PYTHON,
                            "generation_report.py"], cwd=REPO, check=True)
            status(stage="offline_evaluation_complete")
    except Exception as exc:
        status(stage="failed", error=str(exc))
        raise


if __name__ == "__main__":
    main()
