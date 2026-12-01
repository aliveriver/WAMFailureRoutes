"""Pin measured dependency versions and the already fixed experiment configuration."""
import importlib.metadata
import json
from pathlib import Path
import subprocess
import sys

from common import ROOT, STORE, dump, sha


def main():
    names = ["torch", "numpy", "h5py", "pillow", "scikit-learn", "threadpoolctl", "matplotlib"]
    environment = {name: importlib.metadata.version(name) for name in names}
    fact_names = ["torch", "diffusers", "transformers", "accelerate", "peft", "huggingface-hub", "tokenizers", "sentencepiece"]
    code = "import importlib.metadata as m,json; print(json.dumps({n:m.version(n) for n in " + repr(fact_names) + "}))"
    fact = json.loads(subprocess.check_output([str(ROOT / ".venv-fact/bin/python"), "-c", code], text=True))
    dump(ROOT / "environment.lock.json", {
        "main": environment, "fact": fact, "python": sys.version,
        "uv": subprocess.check_output(["/home/duankaidi/.local/bin/uv", "--version"], text=True).strip(),
        "strategy": "uv-created venvs; read-only reuse of the installed model environment; FACT-specific packages in its own venv",
        "fact_native_loader": "fact_python.py provides task-local CUDA library search paths",
    })
    generator = json.loads((STORE / "generator_195/result_2000.json").read_text())
    dump(ROOT / "experiment.json", {
        "manifest_sha256": sha(STORE / "manifest.json"),
        "generator_config": generator["config"], "generator_seed": 195,
        "generator_comparison_step": 2000, "generator_extension_step": 8000,
        "micro_batch": 4, "effective_batch": 16, "optimizer": "AdamW",
        "lr": 1e-4, "weight_decay": .01, "warmup": 100, "clip_grad_norm": 1.,
        "loss": "all-outcome RGB L1 plus success-only normalized-action MSE",
        "scorer_seeds": [195, 196, 197], "scorer_steps": 1000, "scorer_batch": 16,
        "scorer_width": 192, "scorer_encoder_layers": 2, "scorer_decoder_layers": 2,
        "data_split": "original source-isolated train/eval only; formal test locked",
        "bootstrap": {"unit": "source", "iterations": 2000, "seed": 195},
        "comparison_2000_sha256": generator["checkpoint_sha256"],
        "notes": "8k is a scheduled continuation; this configuration does not certify its completion",
    })
    print("Fixed configuration and environment versions recorded")


if __name__ == "__main__":
    main()
