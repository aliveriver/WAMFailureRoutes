"""Wait for a genuinely idle GPU, then run the gated interface validation."""
import csv
import json
import os
from pathlib import Path
import subprocess
import time

from consequence_storage import ROOT, dump

REPO = Path(__file__).resolve().parent
LEGACY = Path("/home/duankaidi/expierence/CureWM")


def query(arguments):
    return list(csv.reader(subprocess.check_output(
        ["nvidia-smi", *arguments, "--format=csv,noheader,nounits"], text=True).splitlines(),
        skipinitialspace=True))


def main():
    if json.loads((ROOT / "pair_audit.json").read_text())["status"] != "qualified":
        raise RuntimeError("Do not wait for model execution before strict pair qualification")
    while True:
        devices = query(["--query-gpu=index,uuid,memory.used,utilization.gpu"])
        occupied = {r[0] for r in query(["--query-compute-apps=gpu_uuid,pid"])}
        idle = [r[0] for r in devices if int(r[2]) <= 100 and int(r[3]) == 0 and r[1] not in occupied]
        dump("interface_wait.json", {
            "status": "launching" if idle else "waiting_gpu", "checked_at": time.time(),
            "devices": devices, "occupied_gpu_uuids": sorted(occupied),
            "rule": "no_existing_compute_process_memory_at_most_100MiB_utilization_zero",
        })
        if idle:
            device = idle[0]
            break
        time.sleep(30)
    env = dict(os.environ)
    env.update({
        "CUDA_VISIBLE_DEVICES": device, "HF_HOME": str(LEGACY / ".cache/huggingface"),
        "HF_HUB_OFFLINE": "1", "HF_HUB_DISABLE_XET": "1", "TRANSFORMERS_OFFLINE": "1",
        "WANDB_MODE": "offline", "DETERMINISTIC": "true", "OMP_NUM_THREADS": "4",
        "OPENBLAS_NUM_THREADS": "1", "PYTHONHASHSEED": "0", "TOKENIZERS_PARALLELISM": "false",
        "TORCH_EXTENSIONS_DIR": str(LEGACY / ".cache/torch_extensions"),
        "TRITON_CACHE_DIR": str(LEGACY / ".cache/triton"),
    })
    with (ROOT / "interface.log").open("w", buffering=1) as log:
        subprocess.run(["nvidia-smi"], stdout=log, stderr=subprocess.STDOUT, check=True)
        result = subprocess.run([
            "/home/duankaidi/.local/bin/uv", "run", "--no-project",
            "--python", str(LEGACY / ".venv-model/bin/python"),
            str(REPO / "consequence_interface.py"),
        ], cwd=REPO, env=env, stdout=log, stderr=subprocess.STDOUT)
    passed = result.returncode == 0 and (ROOT / "interface_validation.json").exists()
    dump("interface_wait.json", {
        "status": "interface_passed" if passed else "interface_failed",
        "CUDA_VISIBLE_DEVICES": device, "returncode": result.returncode, "finished_at": time.time(),
        "log": str(ROOT / "interface.log"),
    })
    if not passed:
        raise SystemExit(result.returncode or 1)


if __name__ == "__main__":
    main()
