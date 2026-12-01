"""Why does split_half report zero usable states, even at K=8?

split_half keeps only states where BOTH halves are non-constant.  If that filter
is wrong (e.g. comparing floats with allclose against the wrong reference), the
main report would silently lose a mandated table.  This prints, per state, the
half-means and which condition rejected it.
"""
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

HERE = Path("/home/Data3/duankaidi/WAMFailureRoutes/headroom_event_chain_20261123/stage1")
sys.path.insert(0, str(HERE))
import analysis as A  # noqa: E402


def main():
    # a hand-made design: 6 states x 4 candidates x 8 columns, candidate means differ
    rng = np.random.default_rng(7)
    K, n_c = 8, 4
    columns = {"success": {}}
    meta = {}
    layers = {}
    for s in range(6):
        sid = f"state_{s}"
        p = np.linspace(0.2, 0.9, n_c)
        for c in range(n_c):
            for j in range(K):
                columns["success"][(sid, c, j + 1)] = float(rng.random() < p[c])
        meta[sid] = {"n_candidates": n_c, "k": 3}
        layers[sid] = "M"
    design = {"columns": columns, "meta": meta, "layers": layers, "columns_N": K,
              "protocol_order": {"M": list(meta)}}
    for label in A.EVENTS:
        design["columns"].setdefault(label, dict(columns["success"]))

    result = A.split_half(design, "M", list(meta))
    print("split_half:", json.dumps(result))

    # reproduce the filter by hand, one state at a time
    for sid in list(meta)[:3]:
        matrix = A.state_matrix(design, "M", "success", sid)
        print(f"\n{sid} matrix:\n{matrix}")
        for chosen in list(combinations(range(K), K // 2))[:3]:
            if 0 in chosen:
                print(f"  chosen={chosen} skipped: contains column 0")
                continue
            rest = [j for j in range(K) if j not in chosen]
            a = matrix[:, list(chosen)].mean(axis=1)
            b = matrix[:, list(rest)].mean(axis=1)
            rejected = np.allclose(a, a[0]) or np.allclose(b, b[0])
            print(f"  chosen={chosen} a={np.round(a,3)} b={np.round(b,3)} "
                  f"a_const={np.allclose(a, a[0])} b_const={np.allclose(b, b[0])} "
                  f"-> {'REJECTED' if rejected else 'kept'}")


if __name__ == "__main__":
    main()
