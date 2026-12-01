"""Accept the repair checkpoint, validate the frozen grid and assemble evidence."""
import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import math
from pathlib import Path
import random
import subprocess

from compare_repair_snapshot import HERE, read, write


def pre_analysis():
    checkpoint = read(HERE / "repair_checkpoint.json")
    plan = read(HERE / "missing_cells.json")
    grid = read(HERE / "repair_complete_grid.json")
    protocol = read(HERE / "protocol.json")
    completed = {tuple(entry["cell"]): entry for entry in checkpoint["completed"]}
    expected = {tuple(cell) for cell in plan["missing"]}
    if not (checkpoint["status"] == "complete" and len(checkpoint["completed"]) == len(completed) == len(expected) == 600
            and completed.keys() == expected and not any(entry["skipped"] for entry in completed.values())):
        raise ValueError("checkpoint does not account for exactly the planned repair cells")
    if not grid["final"] or grid["unique_cells"] != 2240 or any(row["repetitions"] != list(range(1, 9))
            for row in grid["per_state"].values()):
        raise ValueError("complete frozen grid has not been verified")
    for cell, entry in completed.items():
        path = Path(entry["path"])
        sidecar = read(path.with_suffix(".json"))
        recorded = (sidecar["state_id"], sidecar["candidate_slot"], sidecar["repetition"])
        if recorded != cell or path.stat().st_size != entry["bytes"]:
            raise ValueError(f"checkpoint metadata mismatch: {cell}")
        with path.open("rb") as stream:
            digest = hashlib.sha256()
            for chunk in iter(lambda: stream.read(1 << 20), b""):
                digest.update(chunk)
        if digest.hexdigest() != sidecar["data_sha256"]:
            raise ValueError(f"repair output hash mismatch: {cell}")
    seed_check = read(HERE / "repair_seed_check.json")
    rng = random.Random(seed_check["sampling_seed"])
    sampled = [rng.choice(sorted(cell for cell in expected if cell[0] == state))
               for state in rng.sample(sorted({cell[0] for cell in expected}), 3)]
    if [tuple(row["cell"]) for row in seed_check["checks"]] != sampled or not all(
            row["matches"] and row["expected"] == row["observed"] for row in seed_check["checks"]):
        raise ValueError("sampled seed verification failed")
    hashes = {"protocol.json": "b156778dbff8cc7cc7747ddf4cda26eeda546774d620661ae7027026ab038ce6",
              "protocol_final.json": "95077bee4c80b692de08a08a44d4a612407ff0659976410acaf7c8d80248ebbb",
              "../stage0/estimands.md": "b104f8408d885ce3d6e6f78316d4d17f9839c6b10b66ed348c9b5e5c6d6a3bc6"}
    for filename, expected_hash in hashes.items():
        if hashlib.sha256((HERE / filename).read_bytes()).hexdigest() != expected_hash:
            raise ValueError(f"frozen {filename} hash mismatch")
    archived = HERE / "repair_evidence/attempt_20261125_gpu3_env_missing/repair_checkpoint.json"
    earlier = read(archived) if archived.exists() else None
    cumulative = checkpoint["seconds"] + (earlier["seconds"] if earlier else 0)
    if cumulative > 8 * 3600:
        raise ValueError("cumulative repair GPU allocation exceeded the cap")
    guard = read(HERE / "guard_check.json")
    fixture_path = HERE / "repair_evidence/recomputed_cpu/guard_fixtures.json"
    if fixture_path.exists() and fixture_path.stat().st_size:
        guard["synthetic"] = read(fixture_path)
        if not all(guard["synthetic"].values()):
            raise ValueError("synthetic completeness guard checks did not pass")
    else:
        guard["synthetic"] = {"status": "pending_recopy", "source": "check_repair_guard.py"}
    guard["real_complete_grid"] = {key: grid[key] for key in ("final", "coverage", "unique_cells", "layers")}
    guard["real_complete_grid"]["all_repetitions_contiguous"] = True
    guard["real_complete_grid"]["new_hdf5_hashes_verified"] = len(completed)
    guard["real_complete_grid"]["evidence"] = "repair_complete_grid.json"
    write(HERE / "guard_check.json", guard)

    ledger_path = HERE.parent / "RESOURCE_LEDGER.json"
    ledger = read(ledger_path)
    history = ledger.setdefault("history", {})
    if "pre_repair_stage1" not in history:
        history["pre_repair_stage1"] = {"directory_bytes": 9637413688, "unique_cells": 1640,
                                         "coverage": "M 8/30, F 4/8, S 8/32"}
    before = history["pre_repair_stage1"]
    history.setdefault("pre_repair_blocked", "stage1/repair_blocked_20261125.json")
    if earlier:
        history["gpu3_missing_dependency"] = {"checkpoint": str(archived.relative_to(HERE.parent)),
                                               "seconds": earlier["seconds"], "new_runs": 0}
    runs = HERE / "runs"
    files = [path for path in runs.rglob("*") if path.is_file()]
    disk_bytes = int(subprocess.check_output(["du", "-sb", str(runs)]).split()[0])
    ledger["status"] = "repair_grid_complete"
    ledger["stage1"] = {"cells_expected": grid["expected_cells"], "unique_cells": grid["unique_cells"],
                        "missing_cells": grid["missing_cells"], "partial": len(grid["partial_files"]),
                        "duplicate_keys": len(grid["duplicate_keys"]), "parse_errors": len(grid["parse_errors"]),
                        "directory_bytes": disk_bytes, "sidecars": sum(path.suffix == ".json" for path in files),
                        "files_total": len(files), "coverage": grid["coverage"],
                        "inventory_source": "stage1/repair_complete_grid.json and du -sb stage1/runs"}
    local_zone = timezone(timedelta(hours=8))
    ledger["repair"] = {"new_runs": len(completed), "gpu_hours": checkpoint["seconds"] / 3600,
                        "cumulative_gpu_hours": cumulative / 3600,
                        "gpu_start": datetime.fromtimestamp(checkpoint["started_at"], local_zone).isoformat(),
                        "gpu_end": datetime.fromtimestamp(checkpoint["ended_at"], local_zone).isoformat(),
                        "gpu_used_uuid": checkpoint["gpu_uuid"], "wall_seconds": checkpoint["seconds"],
                        "added_run_bytes": sum(entry["bytes"] for entry in completed.values()),
                        "directory_growth_bytes": disk_bytes - before["directory_bytes"],
                        "preflight": "stage1/repair_checkpoint.json:gpu_preflight",
                        "sampled_seed_checks": len(sampled), "errors": 0}
    write(ledger_path, ledger)
    run = ledger["repair"]
    (HERE.parent / "RESOURCE_LEDGER.md").write_text(
        "# 资源账本（第 1 段 v2）\n\n"
        f"- 完整网格 {grid['unique_cells']}/{grid['expected_cells']}，{grid['coverage']}，"
        f"文件 {len(files)} 个，其中 JSON 旁车 {ledger['stage1']['sidecars']} 个。\n"
        f"- 补跑新增 {run['new_runs']} 条，卡 UUID `{run['gpu_used_uuid']}`，"
        f"计时 {run['gpu_start']} 至 {run['gpu_end']}，耗时 {run['gpu_hours']:.3f} 小时。"
        f"计入已归档的环境加载失败后累计 {run['cumulative_gpu_hours']:.3f} 小时。"
        "时间口径为 checkpoint 记录的任务占用时长。\n"
        f"- 新增 HDF5 {run['added_run_bytes']:,} 字节，`runs/` 总计 {disk_bytes:,} 字节，"
        f"较补跑前增加 {run['directory_growth_bytes']:,} 字节（含旁车和目录）。\n"
        "- 来源 `RESOURCE_LEDGER.json:stage1/repair`。用 `stage1/finalize_repair_checks.py --pre-analysis` 复算，"
        "历史值保留在 JSON 的 `history` 和历史快照中。\n", encoding="utf-8")


def post_analysis(directory):
    result = read(directory / "results.json")
    gate = read(directory / "gate.json")
    protocol = read(HERE / "protocol.json")
    perm = result["M"]["permutation_null"]
    if (perm["state_ids"] != protocol["order"]["M"][:10] or perm["repeats"] != 2000
            or not result["info"]["final"] or not gate["final"]):
        raise ValueError("real permutation did not use the first ten frozen M states")
    evidence = HERE / "repair_evidence"
    flow = read(evidence / "flow_and_pairing.json")
    first = read(evidence / "known_answer_protocol.json")
    retest_path = evidence / "known_answer_protocol_retest.json"
    retest = read(retest_path) if retest_path.exists() else None
    synthetic = read(evidence / "permutation_synthetic.json")
    hetero = first["heterogeneous"]
    failed = {row["name"] for row in first["variance_component_tests"]["rows"] if not row["pass"]}
    retested = {row["name"] for row in retest["rows"]} if retest else set()
    checks = {"check1_flow": {"pass": flow["check1_pass"], "evidence": "repair_evidence/flow_and_pairing.json"},
              "check2_known_answer": {"pass": all(hetero["criteria"].values())
                                                and 0 <= hetero["composition_reason_share_of_qualifying"] <= 1
                                                and (not failed or (retest and retest["all_pass"] and failed <= retested)),
                                      "first": first, "retest": retest},
              "check3_permutation": {"pass": synthetic["pass"] and perm["pass"],
                                     "synthetic": synthetic, "real": perm},
              "check4_pairing_boundaries": {"pass": flow["check4_pass"], "detail": flow["check4_pairing_boundaries"]}}
    for event, entry in gate["events"].items():
        if len(entry["state_ids"]) != entry["states_used"] or entry["grid_states"] != entry["states_used"]:
            raise ValueError(f"inconsistent paired denominator: {event}")
    if not math.isclose(gate["G1"]["point"], result["M"]["headroom"]["OL"], abs_tol=1e-12):
        raise ValueError("G1 and M leave-out gain disagree")
    write(directory / "estimator_checks.json", {**checks, "overall_pass": all(row["pass"] for row in checks.values()),
                                               "protocol_sha256": result["info"]["protocol_sha256"]})
    return 0 if all(row["pass"] for row in checks.values()) else 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--pre-analysis", action="store_true")
    mode.add_argument("--post-analysis", type=Path)
    args = parser.parse_args()
    return pre_analysis() if args.pre_analysis else post_analysis(args.post_analysis)


if __name__ == "__main__":
    raise SystemExit(main())
