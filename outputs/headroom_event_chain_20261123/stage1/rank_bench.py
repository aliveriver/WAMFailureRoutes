"""A faster tie-averaged rank, checked against the existing one.

_rank spends its time in a Python while-loop calling np.isclose per element.  With
n=4 that is pure interpreter overhead, and pooled_rank_correlation calls it 480
times per bootstrap resample (2 per (state, column) pair), which is why the G2
interval needs ~11 minutes.

The replacement ranks with argsort + a vectorised tie-average, then the two are
compared on every integer vector of length 4 with values from 0..2 -- the complete
tie pattern space for a K_c=4 candidate set -- plus random length-8 cases.

  python rank_bench.py
"""
import itertools
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path("/home/Data3/duankaidi/WAMFailureRoutes/headroom_event_chain_20261123/stage1")
sys.path.insert(0, str(HERE))
import analysis as A  # noqa: E402


def rank_fast(values):
    """Tie-averaged ranks (1-based), vectorised."""
    values = np.asarray(values, dtype=float)
    n = len(values)
    order = values.argsort(kind="mergesort")
    sorted_values = values[order]
    # boundaries of runs of equal values
    starts = np.ones(n, dtype=bool)
    starts[1:] = sorted_values[1:] != sorted_values[:-1]
    run_id = np.cumsum(starts) - 1
    run_start = np.flatnonzero(starts)
    run_len = np.diff(np.append(run_start, n))
    # average 0-based position within each run, then +1
    avg = run_start + (run_len - 1) / 2.0 + 1.0
    ranks = np.empty(n, dtype=float)
    ranks[order] = avg[run_id]
    return ranks


def check_all_ties():
    bad = []
    for combo in itertools.product(range(3), repeat=4):
        a = np.asarray(combo, dtype=float)
        if not np.allclose(A._rank(a), rank_fast(a)):
            bad.append((combo, A._rank(a).tolist(), rank_fast(a).tolist()))
    rng = np.random.default_rng(0)
    for _ in range(2000):
        a = rng.integers(0, 5, size=8).astype(float)
        if not np.allclose(A._rank(a), rank_fast(a)):
            bad.append(("len8", a.tolist()))
            break
    return bad


def main():
    bad = check_all_ties()
    print(f"tie pattern check: {'OK' if not bad else 'MISMATCH'}"
          f"  (all 81 length-4 vectors over 0..2, plus 2000 length-8 draws)")
    if bad:
        print("  first mismatch:", bad[0])

    n = 2000
    a = np.array([0.0, 1.0, 1.0, 2.0])
    b = np.array([1.0, 0.0, 2.0, 2.0])

    start = time.perf_counter()
    for _ in range(n):
        A._rank(a)
    old = (time.perf_counter() - start) / n
    start = time.perf_counter()
    for _ in range(n):
        rank_fast(a)
    new = (time.perf_counter() - start) / n
    print(f"\n_rank      {old * 1e6:8.1f} us/call")
    print(f"rank_fast  {new * 1e6:8.1f} us/call   speedup {old / new:.1f}x")

    # spearman end-to-end
    start = time.perf_counter()
    for _ in range(n):
        A.spearman(a, b)
    old_s = (time.perf_counter() - start) / n

    def spearman_fast(x, y):
        rx, ry = rank_fast(x), rank_fast(y)
        if rx.std() == 0 or ry.std() == 0:
            return None
        return float(np.corrcoef(rx, ry)[0, 1])

    start = time.perf_counter()
    for _ in range(n):
        spearman_fast(a, b)
    new_s = (time.perf_counter() - start) / n
    print(f"spearman   {old_s * 1e6:8.1f} us/call")
    print(f"  fast     {new_s * 1e6:8.1f} us/call   speedup {old_s / new_s:.1f}x")
    print(f"\nprojected G2 interval: 11.46 min -> {11.46 * new_s / old_s:.2f} min")


if __name__ == "__main__":
    main()
