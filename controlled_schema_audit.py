"""Validate the committed HDF5 layout against the post-collection reader schema."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import h5py


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def actual_layout(path: Path):
    result = {}
    with h5py.File(path, "r") as handle:
        def visit(name, obj):
            if isinstance(obj, h5py.Dataset):
                result[name] = {"shape": list(obj.shape), "dtype": str(obj.dtype)}
        handle.visititems(visit)
    return result


def audit(root: Path, schema_path: Path):
    files = sorted((root / "raw").rglob("*.hdf5"))
    if not files:
        raise RuntimeError("No committed HDF5 files found")
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    required = {
        "model_input/proprio": ("[9]", "float64"),
        "truth/proprio": ("[N+1,9]", "float64"),
        "truth/t_plus_16/proprio": ("[9]", "float64"),
    }
    if schema["model_input"]["proprio"]["shape"] != "[9]":
        raise ValueError("Reader schema has an incorrect model_input/proprio shape")
    if schema["truth"]["proprio"]["shape"] != "[N+1,9]":
        raise ValueError("Reader schema has an incorrect truth/proprio shape")
    shape_counts = {path: Counter() for path in required}
    dtype_counts = {path: Counter() for path in required}
    layout_counts = Counter()
    for path in files:
        layout = actual_layout(path)
        layout_counts[json.dumps(layout, sort_keys=True)] += 1
        for dataset in required:
            if dataset not in layout:
                raise ValueError(f"Missing dataset {dataset} in {path}")
            shape_counts[dataset][str(layout[dataset]["shape"])] += 1
            dtype_counts[dataset][layout[dataset]["dtype"]] += 1
        with h5py.File(path, "r") as handle:
            if handle["model_input/proprio"].shape != (9,):
                raise ValueError(f"Unexpected model_input/proprio shape in {path}")
            if handle["truth/proprio"].shape[1:] != (9,):
                raise ValueError(f"Unexpected truth/proprio shape in {path}")
            if handle["truth/t_plus_16/proprio"].shape != (9,):
                raise ValueError(f"Unexpected t+16 proprio shape in {path}")
    result = {
        "status": "pass",
        "scope": "all committed pilot HDF5 files",
        "files_checked": len(files),
        "schema_path": str(schema_path.resolve()),
        "schema_sha256": sha256_file(schema_path),
        "layout_variants": len(layout_counts),
        "required_dimensions": {
            dataset: {"shapes": dict(shape_counts[dataset]), "dtypes": dict(dtype_counts[dataset])}
            for dataset in required
        },
    }
    target = root / "qa/schema_actual_audit.json"
    temporary = target.with_suffix(".partial.json")
    temporary.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(target)
    print(json.dumps(result, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--schema", type=Path, required=True)
    args = parser.parse_args()
    audit(args.root, args.schema)


if __name__ == "__main__":
    main()
