"""Where does pooled_rank_correlation spend its 67 ms?

Before optimising anything, measure the parts.  state_matrix does 32 dict lookups
per state; kendall_tau_b runs an O(n^2) double loop with n=4; spearman ranks twice.
With 30 states x 8 columns that is 240 (spearman + kendall) pairs per call.
"""
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path("/home/Data3/duankaidi/WAMFailureRoutes/headroom_event_chain_20261123/stage1")
sys.path.insert(0, str(HERE))
import analysis as A  # noqa: E402

K, N_C, N_STATES = 8, 4, 30


def build():
    rng = np.random.default_rng(195)
    columns = {"success": {}}
    meta, layers = {}, {}
    for s in range(N_STATES):
        sid = f"state_{s:03d}"
        p = rng.uniform(0.3, 1.0, N_C)
        for c in range(N_C):
            for j in range(1, K + 1):
                columns["success"][(sid, c, j)] = float(rng.random() < p[c])
        meta[sid] = {"n_candidates": N_C, "k": 3, "source_group": "g",
                     "decision_step": 0, "partition": "fit", "task": "t"}
        layers[sid] = "M"
    for name in A.EVENTS:
        columns[name] = dict(columns["success"])
    return {"columns": columns, "meta": meta, "layers": layers, "columns_N": K,
            "protocol_order": {"M": list(meta)}}


def bench(label, fn, n=20):
    start = time.perf_counter()
    for _ in range(n):
        fn()
    per = (time.perf_counter() - start) / n
    print(f"  {label:46s} {per * 1000:8.2f} ms")
    return per


def main():
    design = build()
    states = list(design["meta"])

    t_matrix = bench("state_matrix x30", lambda: [
        A.state_matrix(design, "M", "success", s) for s in states])
    t_spear = bench("spearman x240", lambda: [
        A.spearman(np.arange(4.0), np.arange(4.0)[::-1]) for _ in range(240)])
    t_kendall = bench("kendall_tau_b x240", lambda: [
        A.kendall_tau_b(np.arange(4.0), np.arange(4.0)[::-1]) for _ in range(240)])
    t_rank = bench("pooled_rank_correlation (baseline)",
                   lambda: A.pooled_rank_correlation(design, "M", "success", states))

    print()
    print(f"  sum of parts: matrix {t_matrix * 1000:.2f} + spearman {t_spear * 1000:.2f}"
          f" + kendall {t_kendall * 1000:.2f} = "
          f"{(t_matrix + t_spear + t_kendall) * 1000:.2f} ms")
    print(f"  measured total: {t_rank * 1000:.2f} ms")
    share = t_kendall / t_rank * 100 if t_rank else 0
    print(f"  kendall share of the call: {share:.1f}%")


if __name__ == "__main__":
    main()
