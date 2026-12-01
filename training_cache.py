"""Shared train-only decoded inputs, checked against the original reader."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from common import STORE, dump, sha
from data import Windows, train_statistics


def rows_sha(rows):
    return hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()


class CachedWindows(Dataset):
    def __init__(self, path, rows, stats, record=None):
        self.path, self.rows = Path(path), rows
        if record is None:
            record = json.loads((self.path / "cache.json").read_text())
            assert record["all_fields_reloaded_and_verified"]
        assert all(r["split"] == "train" for r in rows)
        assert record["rows_sha256"] == rows_sha(rows)
        assert record["manifest_sha256"] == sha(STORE / "manifest.json")
        assert record["all_inputs_equal_original"]
        assert all(sha(self.path / k) == v for k, v in record["files"].items())
        self.images = {k: np.load(self.path / f"{k}.npy", mmap_mode="r") for k in ("current", "future")}
        with np.load(self.path / "conditions.npz") as z:
            self.conditions = {k: z[k] for k in ("actions", "proprio", "language", "success")}
            assert all(np.array_equal(stats[k], z["stats_" + k]) for k in stats)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        result = {k: torch.from_numpy(v[i].copy()).float() / 255 for k, v in self.images.items()}
        result.update({k: torch.from_numpy(np.asarray(v[i]).copy()) for k, v in self.conditions.items()})
        result["index"] = torch.tensor(i)
        return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    manifest = json.loads((STORE / "manifest.json").read_text())
    rows = [r for r in manifest["windows"] if r["split"] == "train"]
    stats = train_statistics(rows)
    args.out.mkdir(parents=True, exist_ok=True)
    assert not (args.out / "cache.json").exists(), "Inspect an existing cache rather than overwrite it"
    images = {k: np.lib.format.open_memmap(args.out / f"{k}.npy", mode="w+", dtype=np.uint8,
               shape=(len(rows), 2, 3, 224, 224)) for k in ("current", "future")}
    conditions = {"actions": np.empty((len(rows), 16, 7), np.float32),
                  "proprio": np.empty((len(rows), 9), np.float32),
                  "language": np.empty((len(rows), 1024), np.float32),
                  "success": np.empty(len(rows), np.float32)}
    original = Windows(rows, 224, stats)
    started = time.monotonic()
    for raw in DataLoader(original, batch_size=16, num_workers=4):
        ids = raw["index"].numpy()
        for k, v in images.items():
            pixels = (raw[k].numpy() * 255).round().astype(np.uint8)
            v[ids] = pixels
            assert torch.equal(torch.from_numpy(v[ids].copy()).float() / 255, raw[k])
        for k, v in conditions.items():
            v[ids] = raw[k].numpy()
        if int(ids[-1]) % 512 == 511:
            print(f"Decoded and verified {int(ids[-1]) + 1}/{len(rows)} train windows", flush=True)
    for value in images.values():
        value.flush()
    np.savez(args.out / "conditions.npz", **conditions, **{"stats_" + k: v for k, v in stats.items()})
    record = {"rows_sha256": rows_sha(rows), "manifest_sha256": sha(STORE / "manifest.json"),
              "windows": len(rows), "all_inputs_equal_original": True,
              "files": {p.name: sha(p) for p in args.out.iterdir() if p.suffix in (".npy", ".npz")},
              "test_content_opened": False, "build_seconds": time.monotonic() - started}
    cached = CachedWindows(args.out, rows, stats, record=record)
    for raw in DataLoader(original, batch_size=16, num_workers=4):
        ids = raw["index"].tolist()
        samples = [cached[i] for i in ids]
        for k in raw:
            reconstructed = torch.stack([sample[k] for sample in samples])
            assert torch.equal(reconstructed, raw[k]), f"Train cache differs in {k}"
    record["all_fields_reloaded_and_verified"] = True
    record["build_and_validation_seconds"] = time.monotonic() - started
    dump(args.out / "cache.json", record)
    print(json.dumps(record), flush=True)


if __name__ == "__main__":
    main()
