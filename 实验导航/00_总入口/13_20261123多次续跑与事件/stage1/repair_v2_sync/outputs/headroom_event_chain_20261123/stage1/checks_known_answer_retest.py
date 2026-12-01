"""Section 9 remedy: for any failing variance-component comparison, double the
replicates once and retest.  This script re-runs only the groups that failed in
`estimator_checks_known.json` with 2x replicates and a million-column reference, and
writes `estimator_checks_known_retest.json`.

Run:  python outputs/headroom_event_chain_20261123/stage1/checks_known_answer_retest.py
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analysis as A  # noqa: E402
import checks_known_answer as CK  # noqa: E402
from scipy_free import normal_quantile  # noqa: E402

OUT = Path(__file__).resolve().parent / "estimator_checks_known_retest.json"
PREV = Path(__file__).resolve().parent / "estimator_checks_known.json"
REPLICATES = 4000


def run_structural(p_b, q, replicates):
    var_c, var_r = [], []
    rng_truth = np.random.default_rng(4242)
    for k, count in CK.M_COMPOSITION:
        probs = np.asarray([1 - q] * k + [p_b] * (4 - k))
        outcomes = rng_truth.random((1_000_000, 4)) < probs
        centered = outcomes - outcomes.mean(axis=1, keepdims=True)
        var_c.extend([outcomes.mean(axis=0).var(ddof=1)] * count)
        var_r.extend([centered.var(axis=0, ddof=1).sum() / 3] * count)
    truth = {"sigma2_c": float(np.mean(var_c)), "sigma2_r": float(np.mean(var_r))}
    truth["rho"] = truth["sigma2_r"] / (truth["sigma2_c"] + truth["sigma2_r"])

    rng = np.random.default_rng(seed=777_000 + int(p_b * 100))
    est_c, est_r, est_rho = [], [], []
    for _ in range(replicates):
        design, _ = CK.m_structural_once(rng, p_b, q)
        pooled = A.pooled_components(design, "M", "success", sorted(design["meta"]), truncate=False)
        est_c.append(pooled["sigma2_c"])
        est_r.append(pooled["sigma2_r"])
        est_rho.append(pooled["rho"])
    return {"p_b": p_b, "q": q, "truth": truth,
            "mean_sigma2_c": float(np.mean(est_c)), "mean_sigma2_r": float(np.mean(est_r)),
            "sd_sigma2_c": float(np.std(est_c, ddof=1)), "sd_sigma2_r": float(np.std(est_r, ddof=1)),
            "mean_rho": float(np.mean(est_rho)),
            "bias_rho": float(np.mean(est_rho) - truth["rho"]),
            "n": replicates}


def main():
    previous = json.loads(PREV.read_text(encoding="utf-8"))
    failing = [row["name"] for row in previous["variance_component_tests"]["rows"] if not row["pass"]]
    print("failed in the first pass:", failing)
    result = {"retested": failing, "replicates": REPLICATES, "rows": []}
    m = len(previous["variance_component_tests"]["rows"])
    z_crit = normal_quantile(1 - 0.01 / (2 * m))
    groups = sorted({float(name.split("_")[1]) for name in failing if name.startswith("structural_")})
    if any(not name.startswith("structural_") for name in failing):
        raise ValueError(f"unsupported retest cases: {failing}")
    for p_b in groups:
        entry = run_structural(p_b, 0.0, REPLICATES)
        result[f"structural_pb_{p_b}"] = entry
        for suffix in ("c", "r"):
            key = "sigma2_" + suffix
            estimate, truth = entry["mean_" + key], entry["truth"][key]
            sd = entry["sd_" + key]
            z = (estimate - truth) / (sd / np.sqrt(entry["n"])) if sd else 0.0
            result["rows"].append({"name": f"structural_{p_b}_{suffix}", "estimate": estimate,
                                   "truth": truth, "z": z, "pass": abs(z) < z_crit})
    result["z_critical"] = z_crit
    result["all_pass"] = all(row["pass"] for row in result["rows"])
    OUT.write_text(json.dumps(result, indent=1, ensure_ascii=False, default=float) + "\n",
                   encoding="utf-8")
    for row in result["rows"]:
        print(f"  {row['name']:22s} est={row['estimate']:.6f} truth={row['truth']:.6f} "
              f"z={row['z']:+.2f} pass={row['pass']}")
    print("retest all_pass:", result["all_pass"])


if __name__ == "__main__":
    main()
