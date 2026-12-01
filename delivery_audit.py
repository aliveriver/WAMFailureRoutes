"""Final source, artifact, budget and portable-inference audit; no formal test data."""
import json
from pathlib import Path
import shutil
import subprocess

from common import ROOT, STORE, LEGACY, dump, sha


def main():
    manifest = json.loads((STORE / "manifest.json").read_text())
    assignments = {}
    for row in manifest["windows"] + manifest["queries"]:
        key = (row["task"], row["source_demo_id"])
        assignments.setdefault(key, set()).add(row["split"])
        if row["future_t"] != row["t"] + 16:
            raise RuntimeError("Temporal horizon changed")
    if any(len(splits) != 1 or not splits <= {"train", "eval"} for splits in assignments.values()):
        raise RuntimeError("Source/split isolation failure")
    checked = 0
    for file, expected in manifest["files"].items():
        if sha(file) != expected:
            raise RuntimeError("Original fixed input changed: " + file)
        checked += 1
        if checked % 200 == 0:
            print(f"Verified {checked} fixed train/eval inputs and metadata files", flush=True)
    integrity = json.loads((STORE / "integrity.json").read_text())
    if not integrity["passed"] or len(integrity["artifacts"]) != 27:
        raise RuntimeError("Scorer/cache certification missing")
    budget = json.loads((ROOT / "storage.json").read_text())
    original = json.loads((LEGACY / "configs/diagnosis_storage.json").read_text())
    if any(budget[k] != value for k, value in original.items() if k != "paths"):
        raise RuntimeError("Historical storage baseline changed")
    total = sum(int(subprocess.check_output(["du", "-sb", p], text=True).split()[0]) for p in budget["paths"])
    cumulative = max(0, total - budget["baseline_bytes"]) + budget.get("already_added_bytes", 0)
    free = {p: shutil.disk_usage(p).free for p in budget["paths"]}
    if cumulative >= budget["limit_bytes"] or min(free.values()) < 30 * 2**30:
        raise RuntimeError("Historical storage budget/reserve failed")
    local = json.loads((STORE / "local_delivery.json").read_text())
    if local["files"]["model_inference.pt"] != sha(STORE / "model_inference.pt"):
        raise RuntimeError("Local model differs from exported model")
    if local["files"]["example_input.npz"] != sha(STORE / "example_input.npz"):
        raise RuntimeError("Local example differs")
    if not local["inference"]["specified_action_unchanged"] or local["inference"]["checkpoint_step"] != 8000:
        raise RuntimeError("Portable inference did not pass")
    if local["project_bytes"] + local["external_uv_cache_allowance_bytes"] + integrity["new_allocation_bytes"] >= 20 * 2**30:
        raise RuntimeError("Combined local/server allocation exceeded 20GiB")
    commit = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
    if local["commit"] != commit:
        raise RuntimeError("Local/server code revisions differ")
    if subprocess.check_output(["git", "-C", str(ROOT), "status", "--porcelain"], text=True).strip():
        raise RuntimeError("Server code worktree not clean")
    if local["report_sha256"] != sha(ROOT / "RESEARCH.md"):
        raise RuntimeError("Local research record differs")
    final = {
        "passed": True, "commit": commit, "fixed_files_verified": checked,
        "source_counts": {name: sum(splits == {name} for splits in assignments.values()) for name in ("train", "eval")},
        "scorers_certified": 27, "cumulative_server_added_bytes": cumulative,
        "historical_limit_bytes": budget["limit_bytes"], "free_bytes": free,
        "local_delivery": local, "server_integrity": integrity,
        "report_sha256": sha(ROOT / "RESEARCH.md"), "test_data_opened": False,
        "label_rule": "original episode flag: success if any post-action check_success succeeds",
        "stopped_or_skipped": ["host reboot interrupted first R195 attempt; incomplete group recovered",
                               "tokenizer TLS failures recovered from local host with fixed hashes",
                               "native FACT offload not needed", "no execution labels for FACT AUROC"],
    }
    dump(STORE / "delivery.json", final)
    print(json.dumps({k:v for k,v in final.items() if k not in ("local_delivery", "server_integrity", "free_bytes")}))


if __name__ == "__main__":
    main()
