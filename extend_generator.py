"""Preserve the 2k comparison and extend training after the running scorer exits."""
import json
from pathlib import Path
import shutil
import subprocess
import sys

from common import ROOT, STORE, log, sha
from continue_pipeline import wait


def main():
    wait("scores_encoded")
    out = STORE / "generator_195"
    old = json.loads((out / "result.json").read_text())
    checkpoint = out / "latest.pt"
    if old["steps"] != 2000 or sha(checkpoint) != old["checkpoint_sha256"]:
        raise RuntimeError("Expected verified 2000-step checkpoint before extension")
    snapshot = out / "comparison_2000.pt"
    if snapshot.exists():
        if sha(snapshot) != old["checkpoint_sha256"]:
            raise RuntimeError("Existing comparison snapshot differs")
    else:
        shutil.copyfile(checkpoint, snapshot)
    shutil.copyfile(out / "result.json", out / "result_2000.json")
    if (STORE / "generator8000.process.json").exists():
        raise RuntimeError("Extension handle already exists; inspect rather than restart")
    log("generator_extension", start_step=2000, end_step=8000,
        rationale="train-monitor RGB L1 decreased from 0.06999 at 1k to 0.06251 at 2k; fixed training-length diagnostic",
        comparison_checkpoint_sha256=sha(snapshot))
    subprocess.run([sys.executable, str(ROOT / "launch.py"), "--name", "generator8000",
                    "--gpu", "auto", "--", "train.py", "--resume", "--steps", "8000",
                    "--seed", "195", "--batch", "4", "--eval-final"], check=True)
    wait("generator8000")
    log("generator_extension_complete", result=str(out / "result.json"))


if __name__ == "__main__":
    main()
