"""Run one native FACT verification, with one OOM-only offload fallback."""
import json
from pathlib import Path
import subprocess
import sys

from common import ROOT, STORE, log
from continue_pipeline import wait


def launch(name, offload=False):
    if not (STORE / (name + ".process.json")).exists():
        command = [sys.executable, str(ROOT / "launch.py"), "--name", name, "--gpu", "auto",
                   "--", "fact_python.py", "fact_infer.py"]
        if offload:
            command.append("--offload")
        subprocess.run(command, cwd=ROOT, check=True)
    wait(name)


def main():
    wait("fact_assets_tokenizer_fixed")
    assets = json.loads((STORE / "fact/assets.json").read_text())
    if not assets.get("temporary_text_weights_removed_after_prompt_cache"):
        raise RuntimeError("Temporary text assets not released")
    log("FACT_ready_for_native_verification", allocated_bytes=assets["new_allocation_bytes"])
    try:
        launch("fact_native")
    except RuntimeError:
        output = (STORE / "fact_native.log").read_text()
        if "CUDA out of memory" not in output and "torch.OutOfMemoryError" not in output:
            raise
        log("FACT_native_OOM_offload_fallback")
        launch("fact_native_offload", offload=True)


if __name__ == "__main__":
    main()
