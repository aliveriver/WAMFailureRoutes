"""Compute r=0 physical events for every recorded candidate (read-only HDF5).

Usage on server:
  python batch_events.py <initial_heights.json> <out.csv> [limit]
"""
import csv
import json
import multiprocessing as mp
import os
import sys
from pathlib import Path

REPO = Path("/home/duankaidi/expierence/WAMFailureRoutes")
CANDIDATES = Path(os.environ.get("HEADROOM_CANDIDATES", str(
    REPO / "outputs/libero_spatial_action_consequence_20261116/"
           "revision_20261118/delivery_20261119/final_audit/candidates.json")))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from events import Thresholds, compute, load_trace  # noqa: E402

HEIGHTS = {}
THRESHOLDS = Thresholds()
COLUMNS = None


def work(row):
    trace = load_trace(row["raw"]["path"])
    record = compute(trace, HEIGHTS[row["source_group"]], THRESHOLDS)
    record.update({"candidate_id": row["candidate_id"], "state_id": row["state_id"],
                   "source_group": row["source_group"], "task": row["task"],
                   "partition": row["partition"], "pilot": row["pilot"],
                   "decision_step": row["decision_step"], "slot": row["slot"]})
    return record


def main(height_path, out_path, limit=None):
    global HEIGHTS, COLUMNS
    HEIGHTS = json.loads(Path(height_path).read_text())["heights"]
    rows = json.loads(CANDIDATES.read_text())
    if limit:
        rows = rows[:int(limit)]
    missing = sorted({r["source_group"] for r in rows} - set(HEIGHTS))
    if missing:
        raise SystemExit(f"missing initial heights for {missing}")
    with mp.Pool(min(24, mp.cpu_count())) as pool:
        records = list(pool.imap_unordered(work, rows, chunksize=4))
    COLUMNS = [key for key in records[0] if key not in ("closed_gaps",)] + ["closed_gaps"]
    records.sort(key=lambda r: r["candidate_id"])
    with open(out_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(records)
    print("rows", len(records), "->", out_path)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None)
