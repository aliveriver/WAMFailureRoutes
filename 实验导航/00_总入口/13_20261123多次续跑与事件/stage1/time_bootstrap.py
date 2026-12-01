"""How long does the G2 bootstrap actually take at the frozen configuration?

Section 5.3 requires 2000 stratified cluster-bootstrap resamples for the Delta-rho
interval, and the same resamples must carry rho_rank and Delta_sel for the paired
differences.  That has only ever been run at K=3 with 400 resamples.  If 2000
resamples at K=8 and 30 states take hours, the gate would be delayed after
collection finishes -- a scheduling problem worth knowing now, not then.

This times each estimator separately on synthetic data of the right shape, then
projects the full run.

  python time_bootstrap.py
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import analysis as A  # noqa: E402

K = 8
N_M = 30
N_C = 4


def make_design(n_states=N_M, k=K, seed=195):
    """Synthetic design with the M-layer shape and a real candidate effect."""
    rng = np.random.default_rng(seed)
    columns = {name: {} for name in ("success",) + A.EVENTS}
    meta, layers = {}, {}
    for s in range(n_states):
        sid = f"state_{s:03d}"
        group = f"source_{s % 20}"
        p = rng.uniform(0.3, 1.0, N_C)
        for c in range(N_C):
            for j in range(1, k + 1):
                columns["success"][(sid, c, j)] = float(rng.random() < p[c])
                for name in A.EVENTS:
                    columns[name][(sid, c, j)] = float(rng.random() < min(1.0, p[c] + 0.1))
        meta[sid] = {"n_candidates": N_C, "k": 3, "source_group": group,
                     "decision_step": 0, "partition": "fit", "task": "t"}
        layers[sid] = "M"
    design = {"columns": columns, "meta": meta, "layers": layers, "columns_N": k,
              "protocol_order": {"M": list(meta)}, "r0": {}, "start": {}}
    return design


def timed(label, fn, repeats=10):
    start = time.perf_counter()
    for _ in range(repeats):
        fn()
    elapsed = (time.perf_counter() - start) / repeats
    print(f"  {label:52s} {elapsed * 1000:8.1f} ms")
    return elapsed


def main():
    design = make_design()
    states = list(design["meta"])
    rng = np.random.default_rng(A.BOOTSTRAP_SEED)

    print(f"synthetic M layer: {len(states)} states, K={K}, {N_C} candidates\n")
    print("per-call cost:")

    def one_resample():
        return A.stratified_bootstrap_indices(design, "M", rng, states)

    def one_components():
        drawn = A.stratified_bootstrap_indices(design, "M", rng, states)
        return A.pooled_components(design, "M", "success", drawn)

    def one_delta():
        drawn = A.stratified_bootstrap_indices(design, "M", rng, states)
        return A.rho_delta(design, "M", "E_lift", drawn)

    def one_rank():
        drawn = A.stratified_bootstrap_indices(design, "M", rng, states)
        return A.pooled_rank_correlation(design, "M", "success", drawn)

    def one_within():
        drawn = A.stratified_bootstrap_indices(design, "M", rng, states)
        return A.delta_rho_within(design, "M", "E_lift", drawn)

    t_draw = timed("resample indices only", one_resample)
    t_comp = timed("+ pooled_components (success)", one_components)
    t_delta = timed("+ rho_delta (E_lift)", one_delta)
    t_rank = timed("+ pooled_rank_correlation (success)", one_rank)
    t_within = timed("+ delta_rho_within (E_lift)", one_within)

    # the gate needs, per resample: 5 labels' components for Delta-rho, the
    # within version, and rank correlations for the events
    per_resample = (5 * (t_comp - t_draw) + t_within + 5 * (t_rank - t_draw) + t_draw)
    print(f"\nprojected per resample for the full gate family: {per_resample * 1000:.1f} ms")

    rows = []
    for n_boot in (200, 400, 2000):
        total = per_resample * n_boot
        rows.append({"n_boot": n_boot, "seconds": round(total, 1),
                     "minutes": round(total / 60, 2)})
        print(f"  {n_boot:5d} resamples -> {total:8.1f} s ({total / 60:6.2f} min)")

    out = {"states": len(states), "K": K, "per_call_ms": {
               "resample": round(t_draw * 1000, 2),
               "components": round(t_comp * 1000, 2),
               "rho_delta": round(t_delta * 1000, 2),
               "rank": round(t_rank * 1000, 2),
               "delta_rho_within": round(t_within * 1000, 2)},
           "per_resample_full_gate_ms": round(per_resample * 1000, 2),
           "projection": rows,
           "note": ("measured on synthetic data of the frozen shape; the real run also "
                    "reads 1640 hdf5 files once, which is a separate fixed cost")}
    (HERE / "bootstrap_timing.json").write_text(
        json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print("\nwrote bootstrap_timing.json")


if __name__ == "__main__":
    main()
