"""S0: asset inventory and immutable manifest, without opening formal test data."""
import json
from pathlib import Path
import shutil
import subprocess
import sys

from common import LEGACY, ROOT, STORE, dump, log, sha, split
from data import build_manifest


def main():
    old_budget_path = LEGACY / "configs/diagnosis_storage.json"
    old_budget = json.loads(old_budget_path.read_text())
    # Preserve every historical baseline field; extend only the accounted paths.
    budget = {**old_budget, "paths": list(old_budget["paths"]) + [str(ROOT), str(STORE)]}
    dump(ROOT / "storage.json", budget)
    manifest = build_manifest()
    from collections import Counter
    denominators = {}
    for name in ("train", "eval"):
        qs = [r for r in manifest["queries"] if split(r) == name]
        ws = [r for r in manifest["windows"] if split(r) == name]
        denominators[name] = {
            "queries_unique": len(qs), "query_failure": sum(r["failure"] for r in qs),
            "pair_mappings": len({p for r in qs for p in r["pair_keys"]}),
            "windows": len(ws), "episodes": len({r["path"] for r in ws}),
            "sources": len({(r["task"], r["source_demo_id"]) for r in ws}),
            "tasks": dict(Counter(r["task"] for r in qs)),
        }
    locks = list((LEGACY / "outputs/diagnosis_full").glob("E2/*.test_claim.json"))
    report = {
        "status": "complete", "denominators": denominators,
        "manifest_sha256": sha(STORE / "manifest.json"),
        "excluded": manifest["excluded"],
        "legacy_budget_sha256": sha(old_budget_path),
        "budget_baseline_preserved": all(budget[k] == v for k, v in old_budget.items() if k != "paths"),
        "test_locks": {str(p): sha(p) for p in locks},
        "free_bytes": {p: shutil.disk_usage(p).free for p in budget["paths"]},
        "python": sys.version, "legacy_commit": manifest["legacy_commit"],
        "uv_environment": str(Path(sys.prefix)),
        "environment_strategy": "uv-created isolated venv; read-only .pth reuse of existing uv model dependencies; no existing environment modified",
        "data_horizon": "t+16 exact; independently stored terminal RGB supported",
        "latent_layout": "B,16,3,28,28; slots=proprio,wrist,primary",
        "test_data_opened": False,
    }
    if min(report["free_bytes"].values()) < 30 * 2**30:
        raise RuntimeError("Insufficient disk reserve")
    dump(STORE / "audit.json", report)
    log("S0_complete", **denominators)


if __name__ == "__main__":
    main()
