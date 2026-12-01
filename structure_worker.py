"""Run the finite prescribed training queue on one explicitly bound GPU."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from common import ROOT, dump, sha


def wait_idle():
    import xml.etree.ElementTree as ET
    physical = int(os.environ["CUDA_VISIBLE_DEVICES"])
    while True:
        status = subprocess.run(["nvidia-smi", "-q", "-x"], check=True, capture_output=True, text=True)
        gpu = ET.fromstring(status.stdout).findall("gpu")[physical]
        used = int(gpu.findtext("fb_memory_usage/used").split()[0])
        if not gpu.findall("processes/process_info") and used <= 128:
            return
        print(f"GPU {physical} busy; leaving existing processes untouched", flush=True)
        time.sleep(30)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--variants", nargs="+", required=True)
    p.add_argument("--seeds", nargs="+", type=int, required=True)
    args = p.parse_args()
    assert os.environ.get("CUDA_VISIBLE_DEVICES", "").isdigit()
    protocol_path = ROOT / "structure_protocol.json"
    protocol = json.loads(protocol_path.read_text())
    out = Path(protocol["output_root"])
    for seed in args.seeds:
        for variant in args.variants:
            run = out / f"{variant}_{seed}"
            result = run / "result.json"
            if result.exists():
                previous = json.loads(result.read_text())
                assert previous["steps"] == protocol["steps"] and previous["config"]["future_mode"] == variant
                assert previous["checkpoint_sha256"] == sha(run / "latest.pt")
                continue
            wait_idle()
            command = [sys.executable, str(ROOT / "train.py"), "--steps", str(protocol["steps"]),
                       "--seed", str(seed), "--future-mode", variant, "--run-dir", str(run),
                       "--training-cache", str(out / "training_inputs")]
            if (run / "latest.pt").exists():
                command.append("--resume")
            dump(out / f"worker_{args.variants[0]}.json",
                 {"status": "training", "variant": variant, "seed": seed,
                  "protocol_sha256": sha(protocol_path), "command": command,
                  "gpu": os.environ["CUDA_VISIBLE_DEVICES"]})
            subprocess.run(command, check=True, cwd=ROOT)
    dump(out / f"worker_{args.variants[0]}.json",
         {"status": "training_complete", "variants": args.variants, "seeds": args.seeds,
          "protocol_sha256": sha(protocol_path)})


if __name__ == "__main__":
    main()
