"""Write or check the portable Stage 2 small-file SHA256 inventory."""
from __future__ import annotations

import argparse
from pathlib import Path

from common import read_json, sha


EVIDENCE_DIRS = (
    "analysis_sources", "baseline_M", "checkpoints", "launch_logs", "history_device_preflight",
    "history_environment_blocked_20261126", "history_initial_draft", "history_pre_delivery",
    "history_storage_preflight", "specs",
)
SMALL_SUFFIXES = {".json", ".md", ".py", ".sha256", ".txt", ".log", ".pid", ".exit"}
MANIFEST = "stage2/SHA256SUMS_stage2.txt"


def small_files(chain):
    stage2 = chain / "stage2"
    files = {chain / name for name in (
        ".gitattributes",
        "RESOURCE_LEDGER.json", "RESOURCE_LEDGER.md", "索引_目录说明.md",
        "stage1/STATUS.md", "stage1/索引_读我先看这里.md", "stage1/POST_FREEZE_CHANGES.md",
    )}
    protocol = read_json(stage2 / "protocol.json")
    files.update(chain / name for name in protocol["bound_files"])
    files.update(path for path in stage2.iterdir() if path.is_file() and path.suffix in SMALL_SUFFIXES)
    for name in EVIDENCE_DIRS:
        folder = stage2 / name
        files.update(path for path in folder.rglob("*") if path.is_file() and path.suffix in SMALL_SUFFIXES
                     and "__pycache__" not in path.relative_to(folder).parts)
    files.discard(chain / MANIFEST)
    return sorted(files, key=lambda path: path.relative_to(chain).as_posix())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chain", required=True, type=Path)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    chain = args.chain.resolve()
    manifest_path = chain / MANIFEST
    if args.write:
        entries = [f"{sha(path)}  {path.relative_to(chain).as_posix()}" for path in small_files(chain)]
        manifest_path.write_text("\n".join(entries) + "\n", encoding="utf-8", newline="\n")
    entries = manifest_path.read_text(encoding="utf-8").splitlines()
    checked = set()
    for entry in entries:
        digest, relative = entry.split("  ", 1)
        path = chain / relative
        if relative in checked or not path.resolve().is_relative_to(chain) or sha(path) != digest:
            raise ValueError(f"invalid, duplicate or changed Stage 2 delivery entry: {relative}")
        checked.add(relative)
    if not checked:
        raise ValueError(f"empty Stage 2 delivery inventory: {manifest_path}")
    expected = {path.relative_to(chain).as_posix() for path in small_files(chain)}
    missing = sorted(expected - checked)
    unexpected = sorted(checked - expected)
    if missing or unexpected:
        raise ValueError(f"Stage 2 delivery inventory mismatch: missing={missing}, unexpected={unexpected}")
    print(f"Verified {len(checked)} Stage 2 small files at {chain}")


if __name__ == "__main__":
    main()
