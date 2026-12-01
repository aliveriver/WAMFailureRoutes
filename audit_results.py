"""Check frozen RGB inputs, scorer metadata and the unchanged formal test lock."""
import json
from pathlib import Path
import subprocess

import numpy as np
import torch

from common import ROOT, STORE, LEGACY, dump, sha


def main():
    torch.set_num_threads(2)
    manifest = json.loads((STORE / "manifest.json").read_text())
    cache = json.loads((STORE / "rgb_195/cache.json").read_text())
    checks = {"manifest": sha(STORE / "manifest.json") == cache["manifest_sha256"]}
    for file, expected in cache["files"].items():
        checks["rgb_" + Path(file).name] = sha(file) == expected
    checks["conditions"] = sha(STORE / "rgb_195/conditions.npz") == cache["conditions_sha256"]
    checks["comparison_2000_checkpoint"] = sha(STORE / "generator_195/comparison_2000.pt") == cache["checkpoint_sha256"]
    valid_checkpoints = {cache["checkpoint_sha256"]}
    for path in sorted(STORE.glob("rgb_195_*/cache.json")):
        extra = json.loads(path.read_text())
        checks[path.parent.name + "_checkpoint"] = (
            extra["generator_step"] == 8000
            and sha(STORE / "generator_195/latest.pt") == extra["checkpoint_sha256"])
        checks[str(path.parent.name) + "_manifest"] = extra["manifest_sha256"] == sha(STORE / "manifest.json")
        for file, expected in extra["files"].items():
            checks[path.parent.name + "_" + Path(file).name] = sha(file) == expected
        checks[path.parent.name + "_conditions"] = sha(path.parent / "conditions.npz") == extra["conditions_sha256"]
        valid_checkpoints.add(extra["checkpoint_sha256"])
    lock = LEGACY / "outputs/diagnosis_full/E2/results.test_claim.json"
    checks["formal_test_lock"] = sha(lock) == "95da0013e3342a6523eb4a08de81a8261ffb875ffce0cefea2e44386bbc2fbe0"
    n_eval = sum(r["split"] == "eval" for r in manifest["queries"])
    artifacts = {}
    for directory_path in sorted(p for p in STORE.glob("scores*") if p.is_dir()):
        directory = directory_path.name
        for result in sorted(directory_path.glob("*/result.json")):
            folder = result.parent
            saved = torch.load(folder / "model.pt", map_location="cpu", weights_only=False)
            scores = np.load(folder / "eval_scores.npy", allow_pickle=False)
            name = directory + "/" + folder.name
            checks[name] = (saved["cache"]["manifest_sha256"] == cache["manifest_sha256"]
                            and saved["cache"]["checkpoint_sha256"] in valid_checkpoints
                            and saved["step"] == 1000 and scores.shape == (n_eval,)
                            and bool(np.isfinite(scores).all())
                            and bool(((scores >= 0) & (scores <= 1)).all()))
            artifacts[name] = {p.name: sha(p) for p in (result, folder / "model.pt", folder / "eval_scores.npy")}
    allocation = sum(int(subprocess.check_output(["du", "-sb", str(p)], text=True).split()[0])
                     for p in (ROOT, STORE))
    fact_dir = STORE / "fact"
    fact_bytes = (int(subprocess.check_output(["du", "-sb", str(fact_dir)], text=True).split()[0])
                  if fact_dir.exists() else 0)
    checks["mainline_12GiB"] = allocation - fact_bytes < 12 * 2**30
    checks["combined_20GiB"] = allocation < 20 * 2**30
    report = {"passed": all(checks.values()), "checks": checks, "artifacts": artifacts,
              "new_allocation_bytes": allocation, "fact_asset_bytes": fact_bytes,
              "mainline_bytes_excluding_fact_assets": allocation - fact_bytes,
              "scope": "completed groups only; running groups not certified",
              "test_data_opened": False}
    dump(STORE / "integrity.json", report)
    print(json.dumps({"passed": report["passed"], "completed_groups": len(artifacts),
                      "new_allocation_bytes": allocation}))
    if not report["passed"]:
        raise RuntimeError("Result integrity check failed")


if __name__ == "__main__":
    main()
