"""Run FACT with task-local loader paths while reusing installed CUDA libraries."""
import os
from pathlib import Path
import sys


def main():
    root = Path(__file__).resolve().parent
    old = Path("/home/duankaidi/expierence/CureWM/.venv-model/lib/python3.10/site-packages")
    libs = root / ".cache/fact_libs"
    libs.mkdir(parents=True, exist_ok=True)
    link, target = libs / "libcudnn.so", old / "nvidia/cudnn/lib/libcudnn.so.9"
    if link.is_symlink():
        if link.resolve() != target.resolve():
            raise RuntimeError("Task-local cuDNN link has unexpected target")
    elif link.exists():
        raise RuntimeError("Task-local cuDNN path is not a symlink")
    else:
        link.symlink_to(target)
    paths = [str(libs), str(old / "torch/lib")] + [str(p) for p in (old / "nvidia").glob("*/lib")]
    env = dict(os.environ, LD_LIBRARY_PATH=":".join(paths))
    python = str(root / ".venv-fact/bin/python")
    os.execve(python, [python, *sys.argv[1:]], env)


if __name__ == "__main__":
    main()
