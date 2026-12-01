"""One-card sequential execution, waiting for a genuinely idle GPU between jobs."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from common import dump
from evidence_data import ROOT
from evidence_models import NAMES


def idle_card():
    snapshot = subprocess.run(["nvidia-smi"], capture_output=True, text=True, check=True).stdout
    with (ROOT / "resource.log").open("a") as log:
        log.write(time.strftime("%Y-%m-%dT%H:%M:%S%z") + "\n" + snapshot)
    rows = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,name,memory.used", "--format=csv,noheader,nounits"], text=True)
    for row in rows.splitlines():
        index, name, memory = [part.strip() for part in row.split(",")]
        pids = subprocess.check_output(
            ["nvidia-smi", "-i", index, "--query-compute-apps=pid", "--format=csv,noheader"], text=True).strip()
        if "4090" in name and int(memory) <= 100 and not pids:
            return index
    return None


def run_job(label, command):
    while True:
        card = idle_card()
        if card is None:
            dump(ROOT / "pipeline_status.json", dict(status="waiting_for_idle_GPU", next_job=label,
                                                     checked_at=time.strftime("%Y-%m-%dT%H:%M:%S%z")))
            time.sleep(60)
            continue
        environment = dict(os.environ, CUDA_VISIBLE_DEVICES=card, CUBLAS_WORKSPACE_CONFIG=":4096:8",
                           XFORMERS_DISABLED="1", OMP_NUM_THREADS="4")
        dump(ROOT / "pipeline_status.json", dict(status="running", job=label, gpu=card,
                                                 started_at=time.strftime("%Y-%m-%dT%H:%M:%S%z")))
        with (ROOT / "pipeline.log").open("a") as log:
            log.write(json.dumps(dict(job=label, command=command, gpu=card)) + "\n")
            log.flush()
            result = subprocess.run([sys.executable, *command], env=environment, stdout=log, stderr=subprocess.STDOUT)
        if result.returncode == 75:
            continue
        if result.returncode:
            dump(ROOT / "pipeline_status.json", dict(status="failed", job=label, returncode=result.returncode))
            raise SystemExit(result.returncode)
        return


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    cache = ROOT / "encoder_cache.json"
    if not cache.exists():
        run_job("encoder_cache", ["evidence_cache.py", "build"])
    if not (ROOT / "smoke.json").exists():
        run_job("smoke", ["evidence_train.py", "smoke"])
    for seed in (195, 196, 197):
        for name in NAMES:
            run = ROOT / "runs" / name / str(seed) / "run.json"
            if run.exists() and json.loads(run.read_text())["status"] == "passed":
                continue
            run_job(f"{name}/{seed}", ["evidence_train.py", "train", "--name", name, "--seed", str(seed)])
    dump(ROOT / "training_complete.json", dict(status="passed", formal_runs=15, steps_per_run=8000))
    if not (ROOT / "scores_complete.json").exists():
        run_job("evaluation_scores", ["evidence_evaluate.py", "predict"])
    subprocess.run([sys.executable, "evidence_evaluate.py", "statistics"], check=True)
    subprocess.run([sys.executable, "evidence_delivery.py"], check=True)
    dump(ROOT / "pipeline_status.json", dict(status="completed_training_and_evaluation",
                                             finished_at=time.strftime("%Y-%m-%dT%H:%M:%S%z")))


if __name__ == "__main__":
    main()
