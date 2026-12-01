"""Summarize Stage E retries without hiding their individual checkpoints."""
from pathlib import Path

from common import read_json


def stage_e_checkpoint(stage2: Path) -> dict:
    checkpoint_dir = Path(stage2) / "checkpoints"
    first_path = checkpoint_dir / "E.json"
    first = read_json(first_path)
    retry_paths = sorted(checkpoint_dir.glob("E_retry*.json"),
                         key=lambda path: 1 if path.stem == "E_retry" else int(path.stem.rsplit("_", 1)[1]))
    if not retry_paths:
        return first

    if (first["phase"] != "E" or first["status"] != "blocked" or first["cells"]
            or first["new_expected"] != 1920 or not first["error"]):
        raise ValueError(f"Stage E initial checkpoint is inconsistent: {first_path}")

    retry_cells = {}
    retries = []
    for number, retry_path in enumerate(retry_paths, 1):
        expected_name = "E_retry" if number == 1 else f"E_retry_{number}"
        retry = read_json(retry_path)
        if (retry["phase"] != "E" or retry["name"] != expected_name
                or retry["protocol_sha256"] != first["protocol_sha256"]
                or retry["status"] not in ("blocked", "completed", "running")
                or (retry["status"] == "running" and number != len(retry_paths))
                or (retry["status"] == "completed" and number != len(retry_paths))):
            raise ValueError(f"Stage E retry checkpoint is inconsistent: {retry_path}")
        if (retry["new_expected"] != 1920 - len(retry_cells)
                or retry["count_before"] != first["count_before"] + len(retry_cells)):
            raise ValueError(
                f"Stage E retry expected set differs from prior exact difference: {retry_path}"
            )
        for record in retry["cells"]:
            key = tuple(record["cell"])
            if key in retry_cells:
                raise ValueError(f"duplicate Stage E retry tuple {key}: {retry_path}")
            retry_cells[key] = record
        if retry["status"] == "completed":
            if retry.get("new_verified") != len(retry["cells"]):
                raise ValueError(
                    f"completed Stage E retry count disagrees with its atomic cells: {retry_path}"
                )
        if retry["status"] in ("blocked", "running") and len(retry["cells"]) >= retry["new_expected"]:
            raise ValueError(f"incomplete Stage E retry is not a strict partial attempt: {retry_path}")
        retries.append(retry)

    first_attempt = {"name": first["name"], "status": first["status"],
                     "gpu_budget_seconds": first["gpu_budget_seconds"],
                     "gpu_preflight": first["gpu_preflight"], "gpu_after": first["gpu_after"],
                     "started_at": first["started_at"], "gpu_finished_at": first["gpu_finished_at"],
                     "error": first["error"], "device_mapping": first.get("device_mapping")}
    retry_attempts = [{key: retry[key] for key in (
        "name", "status", "gpu_budget_seconds", "gpu_preflight", "gpu_after", "started_at",
        "gpu_finished_at", "error", "device_mapping", "gpu_scan", "gpu_scan_file",
        "storage_before", "storage_after") if key in retry} for retry in retries]
    final_retry = retries[-1]
    combined = {**final_retry, "phase": "E", "name": "E", "cells": list(retry_cells.values()),
                "gpu_attempts": [first_attempt, *retry_attempts],
                "new_expected": 1920,
                "started_at": first["started_at"],
                "count_before": first["count_before"],
                "gpu_budget_seconds": first["gpu_budget_seconds"] + sum(retry["gpu_budget_seconds"] for retry in retries),
                "attempt_checkpoints": [str(first_path), *(str(path) for path in retry_paths)]}
    if final_retry["status"] == "completed":
        if len(retry_cells) != 1920:
            raise ValueError(
                f"completed Stage E retries cover {len(retry_cells)} cells, expected 1920"
            )
        combined["new_verified"] = len(retry_cells)
    else:
        combined.pop("new_verified", None)
    return combined
