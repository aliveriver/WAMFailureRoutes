"""Rehearse the whole stage-1 pipeline at the FROZEN configuration, on synthetic data.

Why: every rehearsal so far ran at K=3 with 20 states.  The main measurement will
arrive as K=8 with 70 states, and the budget curve then needs a = 1, 2, 4, 7, the
split-half needs C(8,4)/2 = 35 partitions, and the bucket table needs the full
M/F/S split.  If any of that breaks, it would break after 12.7 GPU-hours of
collection.  This runs the real analysis and gate code at that size first.

The synthetic labels are generated with a known answer so the printed rho can be
compared against the value the design implies.

  python rehearse_final.py --root . --out rehearse_final.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import analysis as A  # noqa: E402
import run_analysis as R  # noqa: E402

FINAL = json.loads((HERE / "protocol_final.json").read_text())
# order_states reads the section 5.1 sampling protocol; protocol_final.json only
# carries the chosen sizes, so build the design from protocol.json and truncate
# the prefix to the frozen n_h below.
PROTOCOL = json.loads((HERE / "protocol.json").read_text())


def synthetic_design(design, m_states, f_states, s_states, columns, seed=195):
    """Fill the design's label store with synthetic Y for a known rho."""
    rng = np.random.default_rng(seed)
    layers = {"M": m_states, "F": f_states, "S": s_states}
    labels = {}
    truth = {}
    for layer, state_ids in layers.items():
        for state_id in state_ids:
            n_c = design["meta"][state_id]["n_candidates"]
            if layer == "F":
                p_c = np.zeros(n_c)
                p_c[:] = 0.05           # all-failure layer: a few successes appear
            elif layer == "S":
                p_c = np.full(n_c, 0.95)  # all-success layer
            else:
                # mixed layer: one failing candidate, the rest succeed at 1-q
                p_c = np.full(n_c, 0.93)
                p_c[0] = 0.40
            matrix = np.zeros((n_c, columns))
            for c_index in range(n_c):
                matrix[c_index, :] = (rng.random(columns) < p_c[c_index]).astype(float)
            key = (layer, state_id)
            labels[key] = matrix
            truth[key] = p_c
    return labels, truth


def pooled_rho_for(design, layer, matrices, columns):
    rows = []
    for matrix in matrices:
        if matrix is None:
            continue
        rows.append(A.state_components(matrix))
    if not rows:
        return None
    s2c = np.mean([(r["MS_c"] - r["MS_r"]) / columns for r in rows])
    s2r = np.mean([r["MS_r"] for r in rows])
    s2c = max(0.0, s2c)
    s2r = max(0.0, s2r)
    denom = s2c + s2r
    return {"sigma2_c": float(s2c), "sigma2_r": float(s2r),
            "rho": (float(s2r / denom) if denom > 0 else None), "states": len(rows)}


def fill_meta_from_manifest(design, manifest_path):
    """The design only knows states that already have runs on disk.

    The rehearsal must sample from the full 562-state frame, so every manifest
    state is added to `meta` and `layers` first; otherwise order_states returns
    ids the design has never seen.
    """
    index = json.loads(Path(manifest_path).read_text())
    by_state = {}
    for row in index:
        by_state.setdefault(row["state_id"], []).append(row)
    added = 0
    for state_id, rows in by_state.items():
        if state_id not in design["meta"]:
            first = rows[0]
            k = sum(1 for r in rows if r["success"])
            design["meta"][state_id] = {"source_group": first["source_group"],
                                        "decision_step": first["decision_step"],
                                        "partition": first["partition"],
                                        "task": first["task"],
                                        "n_candidates": len(rows),
                                        "k": k}
            added += 1
        layer = design["meta"][state_id].get("k")
    for state_id, meta in design["meta"].items():
        k = meta["k"]
        design["layers"][state_id] = ("S" if k == len(range(meta["n_candidates"]))
                                      else "F" if k == 0 else "M")
    return added


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=str(HERE))
    parser.add_argument("--out", default=str(HERE / "rehearse_final.json"))
    args = parser.parse_args()

    columns = FINAL["configuration"]["K"]
    design, info = R.build(Path(args.root), PROTOCOL,
                           str(HERE.parent / "stage0/candidates.json"),
                           str(HERE.parent / "stage0/events/initial_heights.json"))
    design["columns_N"] = columns
    added = fill_meta_from_manifest(design, str(HERE.parent / "stage0/candidates.json"))
    print(f"manifest states added to the design: {added}, "
          f"total meta {len(design['meta'])}")

    order = {layer: A.order_states(design, layer) for layer in ("M", "F", "S")}
    n_m = FINAL["configuration"]["n_M"]
    n_f = FINAL["configuration"]["n_F"]
    n_s = FINAL["configuration"]["n_S"]
    chosen = {"M": order["M"][:n_m], "F": order["F"][:n_f], "S": order["S"][:n_s]}
    print(f"frozen config: K={columns}, M={len(chosen['M'])}, "
          f"F={len(chosen['F'])}, S={len(chosen['S'])}")

    labels, truth = synthetic_design(design, chosen["M"], chosen["F"], chosen["S"], columns)

    # install the synthetic labels in the SAME store the real analysis reads
    # (design["columns"][label][(state_id, slot, repetition)]), otherwise every
    # estimator that goes through state_matrix() would see no data at all.
    for (layer, state_id), matrix in labels.items():
        for c in range(matrix.shape[0]):
            for j in range(matrix.shape[1]):
                design["columns"]["success"][(state_id, c, j + 1)] = float(matrix[c, j])
                for name in A.EVENTS:
                    design["columns"].setdefault(name, {})
                    design["columns"][name][(state_id, c, j + 1)] = float(matrix[c, j])

    results = {}
    for layer in ("M", "F", "S"):
        states = chosen[layer]
        matrices = [labels[(layer, s)] for s in states if (layer, s) in labels]
        pooled = pooled_rho_for(design, layer, matrices, columns)
        budget = {}
        for a in (1, 2, columns // 2, columns - 1):
            try:
                budget[f"a{a}"] = A.pooled_budget(design, layer, a, states)
            except Exception as error:                        # noqa: BLE001
                budget[f"a{a}"] = {"error": repr(error)}
        try:
            split = A.split_half(design, layer, states)
        except Exception as error:                            # noqa: BLE001
            split = {"error": repr(error)}
        try:
            buckets = R.buckets(design, layer, states)
        except Exception as error:                            # noqa: BLE001
            buckets = {"error": repr(error)}
        results[layer] = {"states": len(states), "pooled": pooled,
                          "budget": budget, "split_half": split,
                          "buckets_ok": "error" not in buckets,
                          "buckets_error": buckets.get("error")}
        print(f"  {layer}: states={len(states)} rho={pooled['rho'] if pooled else None} "
              f"budget_keys={sorted(budget)} split={split.get('spearman_brown') if 'error' not in split else split['error']}")

    out = {"columns": columns, "chosen": {k: len(v) for k, v in chosen.items()},
           "results": results,
           "note": "synthetic labels at the frozen configuration; this checks that the "
                   "pipeline runs at K=8, not that the real rho has any value"}
    Path(args.out).write_text(json.dumps(out, indent=1, ensure_ascii=False, default=float) + "\n",
                              encoding="utf-8")
    failures = [f"{layer}:{key}" for layer, entry in results.items()
                for key, value in entry["budget"].items()
                if isinstance(value, dict) and "error" in value]
    print("budget failures:", failures or "none")
    print("buckets ok:", all(entry["buckets_ok"] for entry in results.values()))


if __name__ == "__main__":
    main()
