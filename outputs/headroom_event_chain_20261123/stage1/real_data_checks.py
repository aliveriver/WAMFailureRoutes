"""Real-data checks that need no GPU, using whatever continuations exist.

  (1) Section 9 check 3 on REAL data: permute candidate labels within each
      column and confirm the pre-truncation sigma2_c averages ~0.
  (2) Section 5.3 r=0 class breakdown on the available states: q_hat, p_b_hat,
      e_g, e_b for every event.  This is the direct test of section 1's
      necessary-condition argument, and it says whether the pilot's negative
      Delta-rho is compatible with the structural constraint.
  (3) Section 5.3 bucket table for whatever K is available.

Everything is descriptive of the current (pilot-sized) data and is labelled so;
it is not the stage-1 result.

  python real_data_checks.py --root . --manifest ../stage0/candidates.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "stage0/events"))
import analysis as A  # noqa: E402
import run_analysis as R  # noqa: E402

PROTOCOL = json.loads((HERE / "protocol.json").read_text())


def summarise(values, name):
    arr = np.asarray([v for v in values if v is not None], dtype=float)
    if not len(arr):
        return {"name": name, "n": 0}
    return {"name": name, "n": int(len(arr)), "mean": float(arr.mean()),
            "sd": float(arr.std(ddof=1)) if len(arr) > 1 else None,
            "lo": float(np.percentile(arr, 2.5)), "hi": float(np.percentile(arr, 97.5)),
            "mean_rho": None}


def permutation_real(design, layer, states, repeats=2000):
    """Shuffle candidate labels inside each column; watch pre-truncation sigma2_c."""
    rng = np.random.default_rng(A.BOOTSTRAP_SEED)
    K = design["columns_N"]
    sig_c, rho = [], []
    base = {}
    for state_id in states:
        matrix = A.state_matrix(design, layer, "success", state_id)
        if matrix is None:
            continue
        base[state_id] = matrix
    if not base:
        return None
    for _ in range(repeats):
        total_c = total_r = 0.0
        for state_id, matrix in base.items():
            shuffled = np.empty_like(matrix)
            for j in range(K):
                order = rng.permutation(matrix.shape[0])
                shuffled[:, j] = matrix[order, j]
            comp = A.state_components(shuffled)
            total_c += (comp["MS_c"] - comp["MS_r"]) / K
            total_r += comp["MS_r"]
        total_c /= len(base)
        total_r /= len(base)
        sig_c.append(total_c)
        denom = max(0.0, total_c) + max(0.0, total_r)
        rho.append(max(0.0, total_r) / denom if denom > 0 else np.nan)
    arr = np.asarray(sig_c)
    sd = arr.std(ddof=1)
    z = 0.0 if sd == 0 else arr.mean() / (sd / np.sqrt(len(arr)))
    numpy_rho = np.asarray(rho, dtype=float)
    valid = numpy_rho[~np.isnan(numpy_rho)]
    return {"states": len(base), "repeats": repeats, "sigma2_c_mean": float(arr.mean()),
            "sigma2_c_sd": float(sd), "z_vs_zero": float(z), "pass": bool(abs(z) < 3),
            "rho_median": float(np.median(valid)) if len(valid) else None,
            "rho_lo": float(np.percentile(valid, 2.5)) if len(valid) else None,
            "rho_hi": float(np.percentile(valid, 97.5)) if len(valid) else None}


def class_breakdown(design, layer, states):
    """q_hat / p_b_hat / e_g / e_b with bootstrap intervals over source clusters."""
    breakdown = A.r0_class_breakdown(design, layer, states)
    rng = np.random.default_rng(A.BOOTSTRAP_SEED)
    draws = {"q": [], "p_b": []}
    for label in A.EVENTS:
        draws["e_g_" + label] = []
        draws["e_b_" + label] = []
    n_boot = 400
    for _ in range(n_boot):
        drawn = A.stratified_bootstrap_indices(design, layer, rng, states)
        if not drawn:
            continue
        entry = A.r0_class_breakdown(design, layer, drawn)
        for key in draws:
            value = entry.get(key)
            draws[key].append(np.nan if value is None else value)
    intervals = {}
    for key, values in draws.items():
        arr = np.asarray(values, dtype=float)
        valid = arr[~np.isnan(arr)]
        intervals[key] = ({"lo": float(np.percentile(valid, 2.5)),
                           "hi": float(np.percentile(valid, 97.5)),
                           "n": int(len(valid))} if len(valid) > 20 else None)
    return {"point": breakdown, "intervals": intervals,
            "success_without_event": breakdown["success_without_event"]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=str(HERE))
    parser.add_argument("--manifest", default=str(HERE.parent / "stage0/candidates.json"))
    parser.add_argument("--heights", default=str(HERE.parent / "stage0/events/initial_heights.json"))
    parser.add_argument("--inblock", default=str(HERE.parent / "stage0/events/events_r0.csv"))
    parser.add_argument("--out", default=str(HERE / "real_data_checks.json"))
    args = parser.parse_args()

    design, info = R.build(Path(args.root), PROTOCOL, args.manifest, args.heights)
    R.attach_inblock(design, Path(args.inblock))
    result = {"info": info, "columns": design["columns_N"],
              "note": ("descriptive of the continuations on disk at the time of the run; "
                       "this is pilot-sized data (K=3), not the stage-1 result")}

    per_layer = {}
    for layer in ("M", "F", "S"):
        states = [s for s in A.order_states(design, layer) if s in design["meta"]]
        if not states:
            continue
        entry = {"states": len(states)}
        entry["permutation"] = permutation_real(design, layer, states)
        entry["class_breakdown"] = class_breakdown(design, layer, states)
        entry["buckets"] = R.buckets(design, layer, states)
        per_layer[layer] = entry
    result["layers"] = per_layer

    Path(args.out).write_text(json.dumps(result, indent=1, ensure_ascii=False, default=float) + "\n",
                              encoding="utf-8")
    for layer, entry in per_layer.items():
        perm = entry["permutation"]
        if perm:
            print(f"[{layer}] states={entry['states']} "
                  f"perm z={perm['z_vs_zero']:+.2f} pass={perm['pass']} "
                  f"rho_null={perm['rho_median']}")
        else:
            print(f"[{layer}] states={entry['states']} no permutation")
        point = entry["class_breakdown"]["point"]
        print(f"    q_hat={point['q']} p_b_hat={point['p_b']}  "
              f"e_g_lift={point['e_g_E_lift']} e_b_lift={point['e_b_E_lift']}")
        print(f"    success_without_event={point['success_without_event']}")


if __name__ == "__main__":
    main()
