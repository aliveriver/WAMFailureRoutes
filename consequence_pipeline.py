"""Wait for this cache job, then run gated smoke and formal training serially."""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import time

from consequence_storage import ROOT, dump

REPO = Path(__file__).resolve().parent
UV = "/home/duankaidi/.local/bin/uv"
MODEL_PYTHON = REPO.parent / "CureWM/.venv-model/bin/python"


def idle_devices():
    gpu_text = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,uuid,memory.used,utilization.gpu",
         "--format=csv,noheader,nounits"], text=True)
    process_text = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader,nounits"], text=True)
    devices = list(csv.reader(gpu_text.splitlines(), skipinitialspace=True))
    occupied = {row[0] for row in csv.reader(process_text.splitlines(), skipinitialspace=True)}
    return [row[0] for row in devices if row[1] not in occupied and int(row[2]) <= 100 and int(row[3]) == 0]


def status(stage, **values):
    dump("pipeline.json", {"stage": stage, "pid": os.getpid(), "updated_at": time.time(), **values})


def main():
    while True:
        cache_file = ROOT / "cache_status.json"
        cache = json.loads(cache_file.read_text()) if cache_file.exists() else {}
        if cache.get("status") == "passed":
            break
        pid = cache.get("pid")
        command = Path(f"/proc/{pid}/cmdline")
        if not pid or not command.exists() or b"consequence_cache.py" not in command.read_bytes():
            raise RuntimeError("The expected cache job is no longer live and has not passed")
        status("waiting_cache", cache_pid=pid, completed_conditions=cache.get("completed_conditions"),
               total_conditions=cache.get("total_conditions"))
        time.sleep(30)
    env = dict(os.environ)
    env.update({"OMP_NUM_THREADS": "4", "OPENBLAS_NUM_THREADS": "1", "PYTHONHASHSEED": "0",
                "CUBLAS_WORKSPACE_CONFIG": ":4096:8", "TOKENIZERS_PARALLELISM": "false"})
    for stage in ("smoke", "train"):
        if stage == "smoke" and (ROOT / "smoke.json").exists():
            raise RuntimeError("Smoke record already exists: inspect its provenance before restarting pipeline")
        while True:
            devices = idle_devices()
            if not devices:
                status(f"waiting_GPU_{stage}")
                time.sleep(30)
                continue
            env["CUDA_VISIBLE_DEVICES"] = devices[0]
            with (ROOT / f"{stage}.log").open("a", buffering=1) as log:
                subprocess.run(["nvidia-smi"], stdout=log, stderr=subprocess.STDOUT, check=True)
                child = subprocess.Popen(
                    [UV, "run", "--no-project", "--python", str(REPO / ".venv/bin/python"),
                     str(REPO / "consequence_train.py"), stage],
                    cwd=REPO, env=env, stdout=log, stderr=subprocess.STDOUT)
                status(f"{stage}_running", child_pid=child.pid, CUDA_VISIBLE_DEVICES=devices[0])
                code = child.wait()
            if code == 75:
                status(f"waiting_GPU_{stage}", last_child_returncode=code)
                time.sleep(30)
                continue
            if code != 0:
                raise RuntimeError(f"{stage} failed with code {code}; inspect {ROOT / (stage + '.log')}")
            break
    status("training_finished_evaluation_not_started", training_complete=str(ROOT / "training_complete.json"))


def evaluate_after_training():
    def evaluation_status(stage, **values):
        dump("evaluation_wait.json", {"stage": stage, "pid": os.getpid(),
                                     "updated_at": time.time(), **values})

    if (ROOT / "evaluation.json").exists():
        raise RuntimeError("Evaluation record already exists; inspect before rerunning")
    if not MODEL_PYTHON.is_file():
        raise RuntimeError(f"Verified Cosmos runtime environment is missing: {MODEL_PYTHON}")
    while not (ROOT / "training_complete.json").exists():
        pipeline = json.loads((ROOT / "pipeline.json").read_text())
        if pipeline["stage"] == "failed":
            raise RuntimeError(f"Training pipeline failed: {pipeline}")
        command = Path(f"/proc/{pipeline['pid']}/cmdline")
        if not command.exists() or b"consequence_pipeline.py" not in command.read_bytes():
            raise RuntimeError("Training pipeline exited without a completion record")
        evaluation_status("waiting_training", training_pipeline_pid=pipeline["pid"])
        time.sleep(30)
    completion = json.loads((ROOT / "training_complete.json").read_text())
    if completion["status"] != "passed":
        raise RuntimeError("Training completion did not pass")
    env = dict(os.environ)
    env.update({"OMP_NUM_THREADS": "4", "OPENBLAS_NUM_THREADS": "1", "PYTHONHASHSEED": "0",
                "CUBLAS_WORKSPACE_CONFIG": ":4096:8", "TOKENIZERS_PARALLELISM": "false",
                "HF_HUB_OFFLINE": "1", "HF_HUB_DISABLE_XET": "1", "TRANSFORMERS_OFFLINE": "1"})
    while True:
        devices = idle_devices()
        if not devices:
            evaluation_status("waiting_GPU_evaluation")
            time.sleep(30)
            continue
        env["CUDA_VISIBLE_DEVICES"] = devices[0]
        with (ROOT / "evaluation.log").open("a", buffering=1) as log:
            subprocess.run(["nvidia-smi"], stdout=log, stderr=subprocess.STDOUT, check=True)
            child = subprocess.Popen(
                [UV, "run", "--no-project", "--python", str(MODEL_PYTHON),
                 str(REPO / "consequence_evaluate.py"), "evaluate"],
                cwd=REPO, env=env, stdout=log, stderr=subprocess.STDOUT)
            evaluation_status("evaluation_running", child_pid=child.pid, CUDA_VISIBLE_DEVICES=devices[0])
            code = child.wait()
        if code == 75:
            evaluation_status("waiting_GPU_evaluation", last_child_returncode=code)
            time.sleep(30)
            continue
        if code != 0:
            raise RuntimeError(f"Evaluation failed with code {code}; inspect evaluation.log")
        break
    evaluation_status("evaluation_finished", result=str(ROOT / "evaluation.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--evaluate-after-training", action="store_true")
    args = parser.parse_args()
    try:
        evaluate_after_training() if args.evaluate_after_training else main()
    except Exception as error:
        if args.evaluate_after_training:
            dump("evaluation_wait.json", {"stage": "failed", "pid": os.getpid(),
                                         "updated_at": time.time(),
                                         "error_type": type(error).__name__, "error": str(error)})
        else:
            status("failed", error_type=type(error).__name__, error=str(error))
        raise
