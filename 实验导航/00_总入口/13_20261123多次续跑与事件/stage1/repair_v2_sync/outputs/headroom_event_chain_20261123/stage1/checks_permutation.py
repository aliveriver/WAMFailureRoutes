"""Section 9 estimator check 3: permutation null.

Within each column, shuffle candidate labels independently.  This keeps every
column's marginal rate and destroys the candidate-outcome association, so the
pre-truncation sigma2_c must average zero.

Criteria: |z| of (mean sigma2_c - 0) < 3, with 2000 permutations.  Also reports
the rho distribution and the same permutation on the real stage-1 data once it
exists.

Run:  python outputs/headroom_event_chain_20261123/stage1/checks_permutation.py
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analysis as A  # noqa: E402

OUT = Path(__file__).resolve().parent / "estimator_checks_permutation.json"
PROTOCOL = json.loads((Path(__file__).resolve().parent / "protocol.json").read_text(encoding="utf-8"))
K = 8
N_PERM = 2000
M_FIRST_10 = PROTOCOL["order"]["M"][:10]


def synthetic_design(seed=17):
    """Ten M-like states (k=3) with a real candidate effect and a column effect."""
    rng = np.random.default_rng(seed)
    meta, columns, layers = {}, {n: {} for n in A.LABELS}, {}
    for index, sid in enumerate(M_FIRST_10):
        meta[sid] = {"source_group": f"g{index % 4}", "decision_step": 0, "partition": "fit",
                     "k": 3, "n_candidates": 4, "task": "t"}
        layers[sid] = "M"
        p = np.array([0.95, 0.9, 0.85, 0.35])
        for j in range(1, K + 1):
            b = rng.normal(0, 0.5)
            for c in range(4):
                value = float(rng.random() < 1 / (1 + np.exp(-(np.log(p[c] / (1 - p[c])) + b))))
                columns["success"][(sid, c, j)] = value
                for name in A.EVENTS:
                    columns[name][(sid, c, j)] = value
    return {"protocol": PROTOCOL, "columns": columns, "columns_N": K, "meta": meta,
            "layers": layers, "protocol_order": {"M": M_FIRST_10},
            "r0": {(s, c): 1 if c < 3 else 0 for s in M_FIRST_10 for c in range(4)}}


def permutation_once(design, rng):
    """Shuffle candidate labels within each column, then recompute components."""
    columns = {}
    for name in A.LABELS:
        table = design["columns"][name]
        new = {}
        for j in range(1, design["columns_N"] + 1):
            for s in design["protocol_order"]["M"]:
                candidates = list(range(design["meta"][s]["n_candidates"]))
                order = rng.permutation(len(candidates))
                for position, c in enumerate(candidates):
                    new[(s, c, j)] = table[(s, candidates[order[position]], j)]
        columns[name] = new
    shuffled = dict(design)
    shuffled["columns"] = columns
    return shuffled


def summarise(values):
    values = np.asarray(values, dtype=float)
    valid = values[~np.isnan(values)]
    return {"mean": float(valid.mean()), "sd": float(valid.std(ddof=1)),
            "lo": float(np.percentile(valid, 2.5)), "hi": float(np.percentile(valid, 97.5)),
            "n": int(len(valid))}


def run(design, label, seed=195):
    rng = np.random.default_rng(seed=seed)
    sig_c, sig_r, rhos = [], [], []
    for _ in range(N_PERM):
        shuffled = permutation_once(design, rng)
        pooled = A.pooled_components(shuffled, "M", "success",
                                     design["protocol_order"]["M"], truncate=False)
        sig_c.append(pooled["sigma2_c"])
        sig_r.append(pooled["sigma2_r"])
        total = pooled["sigma2_c"] + pooled["sigma2_r"]
        rhos.append(pooled["sigma2_r"] / total if total else np.nan)
    observed = A.pooled_components(design, "M", "success", design["protocol_order"]["M"],
                                   truncate=False)
    entry = {"label": label, "sigma2_c": summarise(sig_c), "sigma2_r": summarise(sig_r),
             "rho": summarise(rhos), "observed": {"sigma2_c": observed["sigma2_c"],
                                                  "sigma2_r": observed["sigma2_r"],
                                                  "rho": observed["rho"]}}
    sd = entry["sigma2_c"]["sd"]
    mean = entry["sigma2_c"]["mean"]
    entry["z_vs_zero"] = 0.0 if sd == 0 else mean / (sd / np.sqrt(len(sig_c)))
    entry["z_observed_vs_null"] = None if sd == 0 else (observed["sigma2_c"] - mean) / sd
    entry["z_formulas"] = {"z_vs_zero": "mean(null)/(sd(null)/sqrt(B))",
                           "z_observed_vs_null": "(observed-mean(null))/sd(null)"}
    entry["pass"] = abs(entry["z_vs_zero"]) < 3
    return entry


def main():
    design = synthetic_design()
    entry = run(design, "synthetic_10_states", seed=195)
    # seed sensitivity of the |z| < 3 criterion (the null mean is seed-dependent
    # because the pooled MS_c is not exactly unbiased in a finite permutation set)
    seed_scan = []
    for seed in (4242, 991, 20261123, 7, 195):
        scan = run(design, f"synthetic_seed_{seed}", seed=seed)
        seed_scan.append({"seed": seed, "z_vs_zero": scan["z_vs_zero"],
                          "mean_sigma2_c": scan["sigma2_c"]["mean"],
                          "pass": scan["pass"]})
    result = {"n_permutations": N_PERM, "states": M_FIRST_10,
              "synthetic": entry,
              "seed_scan": seed_scan,
              "pass": entry["pass"],
              "seed_scan_pass_rate": float(np.mean([row["pass"] for row in seed_scan])),
              "note": "the synthetic design has a real candidate effect, so the permuted "
                      "sigma2_c is the null scale; the real-data permutation is added after "
                      "stage 1 lands"}
    OUT.write_text(json.dumps(result, indent=1, ensure_ascii=False, default=float) + "\n",
                   encoding="utf-8")
    print(json.dumps(result, indent=1, ensure_ascii=False, default=float))


if __name__ == "__main__":
    main()
