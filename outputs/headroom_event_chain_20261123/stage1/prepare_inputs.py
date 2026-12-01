"""Prepare the two inputs repeated_continuation.py needs, from already-recorded data.

  1. `inputs/<candidate_id>.npz`  the recorded 16x7 executed action block of every
     candidate that will be re-run (read-only source HDF5, copied verbatim).
  2. `states.json`                the state ids to run for a given version.

Creates nothing else. Run on the server with the CPU interpreter:
  python prepare_inputs.py --candidates C.json --out ROOT --states-file states.json --layer M
"""
import argparse
import json
import sys
from pathlib import Path

import h5py
import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidates", required=True)
    parser.add_argument("--protocol", required=True, help="stage1/protocol.json")
    parser.add_argument("--out", required=True)
    parser.add_argument("--layers", default="M", help="comma list: M,F,S")
    parser.add_argument("--n-M", type=int, default=30)
    parser.add_argument("--n-F", type=int, default=8)
    parser.add_argument("--n-S", type=int, default=32)
    args = parser.parse_args()

    protocol = json.loads(Path(args.protocol).read_text())
    counts = {"M": args.n_M, "F": args.n_F, "S": args.n_S}
    chosen = []
    for layer in args.layers.split(","):
        chosen.extend(protocol["order"][layer][:counts[layer]])
    chosen = sorted(set(chosen))

    index = json.loads(Path(args.candidates).read_text())
    wanted = set(chosen)
    rows = [row for row in index if row["state_id"] in wanted]
    missing = wanted - {row["state_id"] for row in rows}
    if missing:
        raise SystemExit(f"states missing from the candidate index: {sorted(missing)}")

    out = Path(args.out)
    (out / "inputs").mkdir(parents=True, exist_ok=True)
    written = 0
    for row in rows:
        block_path = out / "inputs" / (row["candidate_id"] + ".npz")
        if not block_path.exists():
            with h5py.File(row["raw"]["path"], "r") as handle:
                block = handle["actions/executed_actions"][:]
                full = handle["actions/full_executed"][:]
            if block.shape != (16, 7):
                raise ValueError(f"{row['candidate_id']}: unexpected block shape {block.shape}")
            if not np.array_equal(full[:16], block):
                raise ValueError(f"{row['candidate_id']}: recorded block differs from the first 16 executed")
            np.savez_compressed(block_path, executed_actions=block)
            written += 1

    states_file = out / "states.json"
    states_file.write_text(json.dumps(chosen))
    print(json.dumps({"states": len(chosen), "candidates": len(rows), "blocks_written": written,
                      "states_file": str(states_file)}, indent=1))


if __name__ == "__main__":
    main()
