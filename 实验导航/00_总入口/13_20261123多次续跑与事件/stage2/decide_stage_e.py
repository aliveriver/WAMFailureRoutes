"""Record the preregistered Stage E budget and storage decision."""
import argparse
from pathlib import Path

import numpy as np

from common import read_json, write_json
from gpu_preflight import storage
from run_offsets import CAP_SECONDS, CELL_PEAK_BYTES


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chain", required=True, type=Path)
    args = parser.parse_args()
    chain = args.chain.resolve()
    stage2 = chain / "stage2"
    protocol = read_json(stage2 / "protocol.json")
    complete = read_json(stage2 / "complete_grid.json")
    gate = read_json(stage2 / "gate.json")
    checkpoint_dir = stage2 / "checkpoints"
    d_checkpoint = read_json(checkpoint_dir / "D.json")
    if (d_checkpoint["status"] != "completed" or d_checkpoint["new_verified"] != 1248
            or not complete["final"] or complete["coverage"] != "M 30/30"
            or complete["offsets_found"] != 1440 or not gate["final"]
            or gate["design"]["protocol_sha256"] != complete["protocol_sha256"]):
        raise ValueError("Stage E requires complete D, a complete M grid, and a matching final gate")

    records = [read_json(path) for path in sorted(checkpoint_dir.glob("*.json"))]
    gpu_attempt_seconds = []
    for record in records:
        attempts = record.get("gpu_attempts", [])
        if attempts:
            attempt_seconds = sum(row["gpu_budget_seconds"] for row in attempts)
            if abs(attempt_seconds - record["gpu_budget_seconds"]) > 1e-6:
                raise ValueError(f"GPU attempt sums disagree for {record['phase']}: {attempt_seconds} vs {record['gpu_budget_seconds']}")
            gpu_attempt_seconds.append({"phase": record["phase"], "checkpoint": record.get("name"),
                                        "seconds": attempt_seconds})
        else:
            gpu_attempt_seconds.append({"phase": record["phase"], "checkpoint": record.get("name"),
                                        "seconds": record["gpu_budget_seconds"]})
    history_paths = sorted((stage2 / "history_environment_blocked_20261126/checkpoints").glob("C_attempt*.json"))
    history = [read_json(path) for path in history_paths]
    prior_seconds = protocol["historical_gpu_allowance_seconds"] + sum(row["seconds"] for row in gpu_attempt_seconds)
    history_seconds = sum(row["gpu_budget_seconds"] for row in history)
    accounted_before = prior_seconds + history_seconds
    available = CAP_SECONDS - accounted_before

    manifest = read_json(chain / protocol["manifest"])
    expected_steps = [220 - row["decision_step"] for row in manifest["extension_entries"]
                      if row["offset_slot"] != 0]
    if len(expected_steps) != 1920 or any(steps <= 0 for steps in expected_steps):
        raise ValueError(f"invalid Stage E manifest projection: {len(expected_steps)} cells")
    measured = [row["elapsed_seconds"] / row["steps"] for row in d_checkpoint["cells"]]
    if len(measured) != 1248 or not np.isfinite(measured).all():
        raise ValueError(f"D throughput evidence is incomplete: {len(measured)} cells")
    seconds_per_step_p90 = float(np.percentile(measured, 90))
    gpu_projection = 180.0 + seconds_per_step_p90 * sum(expected_steps)
    gpu_safety_seconds = 120.0
    project_storage = storage(chain.parent, CELL_PEAK_BYTES * len(expected_steps))
    prerequisites = {
        "D_completed": d_checkpoint["status"] == "completed" and d_checkpoint["new_verified"] == 1248,
        "M_complete": complete["final"] is True and complete["offsets_found"] == 1440,
        "G1_prime_pass": gate["G1_prime"]["pass"] is True,
        "protocol_match": gate["design"]["protocol_sha256"] == complete["protocol_sha256"],
    }
    budget_pass = gpu_projection + gpu_safety_seconds <= available
    storage_pass = project_storage["pass"] is True
    run = all(prerequisites.values()) and budget_pass and storage_pass
    result = {
        "final": True,
        "decision": "run" if run else "do_not_run",
        "status": "authorized_by_preregistered_gates" if run else "not_run_by_preregistered_gate",
        "prerequisites": prerequisites,
        "G1_prime": gate["G1_prime"],
        "expected_offset_cells": len(expected_steps),
        "measured_D_cells": len(measured),
        "D_seconds_per_step_p90": seconds_per_step_p90,
        "projected_E_gpu_seconds": gpu_projection,
        "gpu_safety_seconds": gpu_safety_seconds,
        "accounted_gpu_seconds_before_E": accounted_before,
        "accounted_gpu_hours_before_E": accounted_before / 3600,
        "remaining_gpu_seconds": available,
        "gpu_cap_seconds": CAP_SECONDS,
        "gpu_projection_pass": budget_pass,
        "storage_projection": project_storage,
        "storage_pass": storage_pass,
        "history_attempts_included": [
            {"file": path.relative_to(stage2).as_posix(), "seconds": row["gpu_budget_seconds"],
             "status": row["status"]}
            for path, row in zip(history_paths, history)
        ],
        "checkpoint_gpu_seconds": gpu_attempt_seconds,
        "note": "F/S is a descriptive weighted extension only; M-layer gates remain unchanged.",
    }
    write_json(stage2 / "E_decision.json", result)
    print(result["decision"], "G1′", prerequisites["G1_prime_pass"],
          "GPU forecast/safety", round(gpu_projection + gpu_safety_seconds, 1),
          "available", round(available, 1), "storage", storage_pass)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
