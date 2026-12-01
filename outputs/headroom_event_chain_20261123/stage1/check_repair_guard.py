"""Exercise the stage-1 grid guard without touching measured HDF5 files."""
import json
import tempfile
from pathlib import Path

import h5py

from validate_stage1_complete import validate

HERE = Path(__file__).resolve().parent


def test_cases():
    protocol = HERE / "protocol.json"
    final = HERE / "protocol_final.json"
    order = json.loads(protocol.read_text(encoding="utf-8"))["order"]
    config = json.loads(final.read_text(encoding="utf-8"))["configuration"]
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        runs = root / "runs"
        runs.mkdir()
        duplicate_source = None
        for layer in "MFS":
            for state in order[layer][:config[f"n_{layer}"]]:
                for slot in range(4):
                    for rep in config["repetitions"]:
                        path = runs / f"{state}-{slot}-{rep}.hdf5"
                        with h5py.File(path, "x") as handle:
                            handle.attrs["metadata"] = json.dumps(dict(state_id=state, candidate_slot=slot, repetition=rep))
                        duplicate_source = path
        result = validate(root, protocol, final)
        checks = {"full_grid_accepted": result["final"],
                  "every_column_contiguous": all(row["repetitions"] == list(range(1, 9)) for row in result["per_state"].values())}
        duplicate = runs / "duplicate.hdf5"
        duplicate.write_bytes(duplicate_source.read_bytes())
        result = validate(root, protocol, final)
        checks["duplicate_rejected"] = not result["accepted"] and len(result["duplicate_keys"]) == 1
        duplicate.unlink()
        partial = runs / "orphan.partial.hdf5"
        partial.touch()
        result = validate(root, protocol, final)
        checks["partial_rejected"] = not result["accepted"] and len(result["partial_files"]) == 1
        partial.unlink()
        duplicate_source.write_bytes(b"not an HDF5 file")
        result = validate(root, protocol, final)
        checks["parse_error_rejected"] = not result["accepted"] and len(result["parse_errors"]) == 1
        return checks


if __name__ == "__main__":
    checks = test_cases()
    print(json.dumps(checks, indent=2))
    raise SystemExit(0 if all(checks.values()) else 1)
