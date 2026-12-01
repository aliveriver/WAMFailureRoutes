"""CPU diagnostics of fixed-candidate RGB consequences, grouped by source."""
import json
import argparse
import re
from collections import defaultdict

import numpy as np

from common import STORE, dump, sha
from metrics import pair_table


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", default="")
    args = parser.parse_args()
    if args.tag and not re.fullmatch(r"[A-Za-z0-9_]+", args.tag):
        raise ValueError("Invalid cache tag")
    suffix = "_" + args.tag if args.tag else ""
    manifest = json.loads((STORE / "manifest.json").read_text())
    folder = STORE / ("rgb_195" + suffix)
    cache = json.loads((folder / "cache.json").read_text())
    if cache["manifest_sha256"] != sha(STORE / "manifest.json"):
        raise RuntimeError("RGB/manifest mismatch")
    pred = np.load(folder / "predicted.npy", mmap_mode="r")
    real = np.load(folder / "real.npy", mmap_mode="r")
    current = np.load(folder / "current.npy", mmap_mode="r")
    rows, records = manifest["queries"], []
    for key, success, failure in pair_table(rows):
        if rows[success]["split"] != "eval":
            continue
        if not np.array_equal(current[success], current[failure]):
            raise RuntimeError("Pair current RGB differs")
        dp = (pred[failure].astype(np.float32) - pred[success].astype(np.float32)) / 255
        dr = (real[failure].astype(np.float32) - real[success].astype(np.float32)) / 255
        pn, rn = float(np.linalg.norm(dp)), float(np.linalg.norm(dr))
        records.append({
            "source": list(key), "success_index": success, "failure_index": failure,
            "predicted_pair_l1": float(np.abs(dp).mean()),
            "real_pair_l1": float(np.abs(dr).mean()),
            "real_pair_max_abs": float(np.abs(dr).max()),
            "contrast_cosine": float(np.sum(dp * dr) / (pn * rn)) if pn > 0 and rn > 0 else None,
        })
    grouped = defaultdict(list)
    totals = np.zeros(6, dtype=np.float64)
    for i, row in enumerate(rows):
        if row["split"] != "eval":
            continue
        a = current[i].astype(np.float32) / 255
        b = real[i].astype(np.float32) / 255
        prediction = pred[i].astype(np.float32) / 255
        difference = np.abs(b - a)
        floor = np.maximum(difference - .5, 0)
        mask = np.broadcast_to(difference.mean(1, keepdims=True) > .05, difference.shape)
        totals += [floor.sum(), difference.size, (difference > .5).sum(),
                   np.abs(prediction - b).sum(), floor[mask].sum(), mask.sum()]
    range_report = {
        "eval_unique_queries": sum(r["split"] == "eval" for r in rows), "residual_scale": .5,
        "unreachable_channel_fraction": totals[2] / totals[1],
        "unavoidable_global_l1_floor": totals[0] / totals[1],
        "actual_query_prediction_l1": totals[3] / totals[1],
        "unavoidable_change_region_l1_floor": totals[4] / totals[5],
        "generator_checkpoint_sha256": cache["checkpoint_sha256"],
        "manifest_sha256": cache["manifest_sha256"],
        "note": "decoder reachable-range floor; not a causal attribution of total training error",
    }
    dump(STORE / ("decoder_range" + suffix + ".json"), range_report)
    for row in records:
        grouped[tuple(row["source"])].append(row)
    metrics = ("predicted_pair_l1", "real_pair_l1", "contrast_cosine")
    source_means = {m: [np.mean([r[m] for r in values if r[m] is not None])
                        for values in grouped.values()] for m in metrics}
    rng = np.random.default_rng(195)
    ids = rng.integers(len(grouped), size=(2000, len(grouped)))
    summary = {}
    for name, values in source_means.items():
        values = np.asarray(values)
        draws = np.nanmean(values[ids], axis=1)
        summary[name] = {"source_equal_mean": float(np.nanmean(values)),
                         "source_bootstrap_ci95": np.quantile(draws, [.025, .975]).tolist()}
    result = {
        "pairs": len(records), "independent_sources": len(grouped), "summary": summary,
        "exact_same_real_future_pairs": sum(r["real_pair_max_abs"] == 0 for r in records),
        "real_pair_global_l1_below_one_uint8_level": sum(r["real_pair_l1"] < 1 / 255 for r in records),
        "threshold_note": "1/255 is a descriptive mean RGB difference threshold, not perceptual equivalence or failure onset",
        "interpretation": "Contrast alignment describes these RGB differences only; it does not establish physical understanding",
        "records": records, "generator_checkpoint_sha256": cache["checkpoint_sha256"],
    }
    dump(STORE / ("rgb_pairs" + suffix + ".json"), result)
    print(json.dumps({k: v for k, v in result.items() if k != "records"}))


if __name__ == "__main__":
    main()
