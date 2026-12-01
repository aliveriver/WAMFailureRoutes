"""Run the frozen experiment with the audited EGL UUID preflight correction."""
from pathlib import Path

from common import sha
import gpu_preflight
import run_offsets
from egl_uuid import checked_egl_uuid


def main():
    stage2 = Path(__file__).resolve().parent
    checksum = stage2 / "execution_revision.sha256"
    manifest = [line.split() for line in checksum.read_text(encoding="ascii").splitlines()]
    if {name for _, name in manifest} != {"egl_uuid.py", "launch_offsets.py"} or len(manifest) != 2:
        raise ValueError(f"invalid execution revision index: {checksum}")
    for expected, name in manifest:
        if sha(stage2 / name) != expected:
            raise ValueError(f"execution revision changed: {stage2 / name}")
    print(f"EGL operational correction verified; execution_revision SHA256={sha(checksum)}", flush=True)
    gpu_preflight.checked_egl = checked_egl_uuid
    run_offsets.main()


if __name__ == "__main__":
    main()
