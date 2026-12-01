"""Blind threshold scan on fit-partition physical fields (no success labels).

Reads only events_r0.csv raw columns and the HDF5 physical fields of fit rows.
Run on server:  python blind_thresholds.py events_r0.csv threshold_scan.json
"""
import json
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from events import load_trace, runs  # noqa: E402

REPO = Path("/home/duankaidi/expierence/WAMFailureRoutes")
CANDIDATES = Path("/home/Data3/duankaidi/WAMFailureRoutes/headroom_event_chain_20261123/stage0/candidates.json")


def quantiles(values):
    values = np.asarray(values, dtype=float)
    if not len(values):
        return {}
    return {f"p{int(q * 100)}": float(np.quantile(values, q)) for q in (0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0)}


def lift_job(item):
    row, z_initial, cms = item
    trace = load_trace(row["raw"]["path"])
    z = trace.pose_z
    out = {}
    for cm in cms:
        mask = z >= z_initial + cm / 100.0
        lengths = [length for _, length in runs(mask)]
        out[str(cm)] = max(lengths, default=0)
    return out


def main(csv_path, out_path):
    import csv as csv_module
    with open(csv_path, encoding="utf-8") as handle:
        events = list(csv_module.DictReader(handle))
    rows = json.loads(CANDIDATES.read_text())
    fit = [row for row in rows if row["partition"] == "fit"]
    heights = json.loads((Path(csv_path).parent / "initial_heights.json").read_text())["heights"]

    contact_lengths = [int(e["longest_contact_run"]) for e in events if e["partition"] == "fit"]
    lift_max = [float(e["max_z_above_initial_m"]) for e in events if e["partition"] == "fit"]
    gap_lengths = [int(e["max_closed_gap"]) for e in events if e["partition"] == "fit"]
    gap_drops = [float(e["max_closed_gap_drop_m"]) for e in events if e["partition"] == "fit"]

    cms = [1, 2, 3, 4, 5, 6]
    with mp.Pool(min(24, mp.cpu_count())) as pool:
        lift_records = list(pool.imap(lift_job, [(row, heights[row["source_group"]], cms) for row in fit], chunksize=4))
    lift_longest = {str(cm): [rec[str(cm)] for rec in lift_records] for cm in cms}

    result = {
        "partition": "fit",
        "n_candidates": len(fit),
        "n_states": len({row["state_id"] for row in fit}),
        "labels_used": False,
        "contact_run_lengths": quantiles(contact_lengths),
        "contact_event_rate_by_threshold": {
            str(t): float(np.mean([length >= t for length in contact_lengths])) for t in range(1, 11)},
        "max_z_above_initial": quantiles(lift_max),
        "lift_longest_run_quantiles_by_cm": {str(cm): quantiles(lift_longest[str(cm)]) for cm in cms},
        "lift_event_rate_by_cm": {
            str(cm): float(np.mean([length >= 3 for length in lift_longest[str(cm)]])) for cm in cms},
        "max_closed_gap": quantiles(gap_lengths),
        "candidates_with_any_gap": float(np.mean([length > 0 for length in gap_lengths])),
        "max_closed_gap_drop": quantiles(gap_drops),
        "drop_event_rate_by_rule": {
            f"gap>={g},drop>={d}cm": float(np.mean([(length >= g and drop >= d / 100.0)
                                                     for length, drop in zip(gap_lengths, gap_drops)]))
            for g in (3, 5, 8) for d in (1, 2, 3)},
        "chosen": {"contact_steps": 3, "lift_cm": 3.0, "drop_gap_steps": 5, "drop_cm": 2.0},
    }
    Path(out_path).write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result, indent=1)[:4000])


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
