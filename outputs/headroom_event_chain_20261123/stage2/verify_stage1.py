"""Recheck the authoritative, read-only Stage 1 baseline on the data host."""
import argparse
import hashlib
import json
import sys
from pathlib import Path


def sha(path):
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(2**20), b""):
            digest.update(chunk)
        return digest.hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def verify(chain, reference):
    stage1 = chain / "stage1"
    names = ("stage1/protocol.json", "stage1/protocol_final.json", "stage0/estimands.md",
             "stage0/events/events.py", "stage1/results.json", "stage1/gate.json", "stage1/report.md",
             "stage1/交付_第1段结论_v2.md", "stage1/repair_checkpoint.json", "stage1/missing_cells.json")
    hashes = {}
    for name in names:
        actual, expected = sha(chain / name), reference[name]
        if actual != expected:
            raise ValueError(f"{chain / name}: observed {actual}, recorded {expected}")
        hashes[name] = actual

    sys.path.insert(0, str(stage1))
    from validate_stage1_complete import require_grid
    from numbers_check import delivery

    grid = require_grid(stage1, stage1 / "protocol.json", stage1 / "protocol_final.json")
    if (grid["expected_cells"], grid["files_complete"], grid["unique_cells"]) != (2240, 2240, 2240):
        raise ValueError(f"{stage1}: actual run inventory does not contain 2240 unique cells")
    for layer, count in {"M": 30, "F": 8, "S": 32}.items():
        if (grid["layers"][layer]["complete_states"], grid["layers"][layer]["expected_states"]) != (count, count):
            raise ValueError(f"{stage1}: incorrect layer coverage for {layer}: {grid['layers'][layer]}")
    if any(row["repetitions"] != list(range(1, 9)) for row in grid["per_state"].values()):
        raise ValueError(f"{stage1}: discontinuous repetitions")

    plan = {tuple(cell) for cell in read(stage1 / "missing_cells.json")["missing"]}
    checkpoint = read(stage1 / "repair_checkpoint.json")
    verified = set()
    for row in checkpoint["completed"]:
        cell = tuple(row["cell"])
        path = Path(row["path"])
        state, slot, rep = cell
        if (cell in verified or cell not in plan or row["skipped"]
                or path != stage1 / "runs" / state / f"r{rep}" / f"{row['repeat_id']}.hdf5"):
            raise ValueError(f"invalid/repeated repair checkpoint row {cell}: {path}")
        meta = read(path.with_suffix(".json"))
        if ((meta["state_id"], meta["candidate_slot"], meta["repetition"]) != (state, slot, rep)
                or path.stat().st_size != row["bytes"] or sha(path) != meta["data_sha256"]):
            raise ValueError(f"repair checkpoint data, sidecar or SHA256 mismatch {cell}: {path}")
        verified.add(cell)
    if checkpoint["status"] != "complete" or len(plan) != 600 or verified != plan:
        raise ValueError(f"repair plan/checkpoint mismatch: {sorted(verified ^ plan)}")

    results, gate = read(stage1 / "results.json"), read(stage1 / "gate.json")
    info = results["info"]
    if (info["runs"] != 2240 or info["repeats"] != list(range(1, 9)) or info["skipped"]
            or info["columns_used"] != 8 or info["layers"] != grid["layers"]
            or info["protocol_sha256"] != hashes["stage1/protocol.json"]
            or any(info[key] != grid[key] or gate[key] != grid[key] for key in ("final", "partial", "coverage"))
            or any(gate["design"][key] != info[key] for key in gate["design"])):
        raise ValueError("Stage 1 results and gate are not tied to the live complete grid")
    rendered, _ = delivery(stage1)
    if rendered.encode("utf-8") != (stage1 / "交付_第1段结论_v2.md").read_bytes():
        raise ValueError("Stage 1 v2 delivery does not match current complete-grid sources")
    return {"status": "pass", "hashes": hashes, "repair_manifest": "stage1/repair_checkpoint.json",
            "repair_files_hash_verified": len(verified), "grid": grid, "delivery_bytes_match": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chain", required=True, type=Path)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    result = verify(args.chain.resolve(), read(args.reference))
    args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(result["grid"]["coverage"], result["grid"]["unique_cells"], "repair hashes", result["repair_files_hash_verified"])


if __name__ == "__main__":
    main()
