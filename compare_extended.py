"""Wait for the verified 8k checkpoint, then compare fixed-cache RGB pathways."""
import subprocess
import sys

from common import ROOT, STORE, log
from continue_pipeline import wait


def stage(name, command):
    if not (STORE / (name + ".process.json")).exists():
        subprocess.run([sys.executable, str(ROOT / "launch.py"), "--name", name,
                        "--gpu", "auto", "--", *command], cwd=ROOT, check=True)
    wait(name)


def main():
    wait("generator8000")
    stage("rgb8000", ["cache_rgb.py", "--seed", "195", "--tag", "step8000", "--required-step", "8000"])
    stage("scores8000", ["score.py", "--generator-seed", "195", "--encode-future",
                         "--cache-tag", "step8000", "--seeds", "195", "196", "197", "--steps", "1000"])
    log("extended_generator_comparison_complete", report=str(STORE / "e3_encoded_step8000.json"))


if __name__ == "__main__":
    main()
