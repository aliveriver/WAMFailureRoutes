"""The five zero-O^L states: no candidate differences, or differences that do not generalise?

G1's decomposition shows 8 states with a complete grid, of which 5 have O^L exactly 0 and 3 carry
94.7% of the total.  "O^L = 0" is ambiguous and the two readings mean opposite things for the
research question:

  - if O^1 is also 0, the state has no candidate separation on any single column either; there is
    simply nothing to select, and the state is uninformative rather than adverse;
  - if O^1 > 0 while O^L = 0, candidates DO differ within each column, but which candidate looks
    best on one column does not carry to the next -- the differences are column-specific noise,
    which is exactly the phenomenon the whole measurement is about.

Conflating those would let a reader conclude "selection space exists but is small" when the truth
could be "selection space exists and is pure noise".  This prints O^1 and O^L side by side per
state, and classifies each.
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path("/home/duankaidi/WAMFailureRoutes/headroom_event_chain_20261123/stage1")
HERE = Path("/home/Data3/duankaidi/WAMFailureRoutes/headroom_event_chain_20261123/stage1")
sys.path.insert(0, str(HERE))
import run_analysis as R  # noqa: E402

MANIFEST = ("/home/Data3/duankaidi/WAMFailureRoutes/libero_spatial_action_consequence_20261116"
            "/revision_20261118/delivery_20261119/final_audit/candidates.json")


def main():
    protocol = json.loads((HERE / "protocol.json").read_text())
    design, info = R.build(HERE, protocol, MANIFEST,
                           str(HERE.parent / "stage0" / "events" / "initial_heights.json"))
    n_m = json.loads((HERE / "protocol_final.json").read_text())["configuration"]["n_M"]
    states = [s for s in protocol["order"]["M"][:n_m] if s in design["meta"]]
    K = design["columns_N"]
    print(f"K={K}")
    print()
    print(f"{'state':40s} {'k':>2s} {'O^1':>7s} {'O^L':>7s} {'reading':>28s}")
    rows = []
    for s in states:
        n_c = design["meta"][s].get("n_candidates") or 4
        mat = np.full((n_c, K), np.nan)
        ok = True
        for c in range(n_c):
            for j in range(1, K + 1):
                v = design["columns"]["success"].get((s, c, j))
                if v is None:
                    ok = False
                    break
                mat[c, j - 1] = float(v)
            if not ok:
                break
        if not ok:
            continue
        k = mat.shape[1]
        o1 = float(np.mean([mat[:, j].max() - mat[:, j].mean() for j in range(k)]))
        vals = []
        for j in range(k):
            others = [jj for jj in range(k) if jj != j]
            means = mat[:, others].mean(axis=1)
            best = np.flatnonzero(means == means.max())
            vals.append(mat[best, j].mean() - mat[:, j].mean())
        ol = float(np.mean(vals))
        if o1 <= 1e-12 and ol <= 1e-12:
            reading = "no separation at all"
        elif o1 > 1e-12 and ol <= 1e-12:
            reading = "separates but does NOT generalise"
        elif o1 > 0 and ol > 0:
            reading = "separates and generalises"
        else:
            reading = "O^L > 0 without O^1 (check)"
        print(f"{s[:40]:40s} {design['meta'][s]['k']:2d} {o1:7.4f} {ol:7.4f} {reading:>28s}")
        rows.append({"state": s, "k": design["meta"][s]["k"], "o1": o1, "ol": ol,
                     "reading": reading})

    print()
    zero_ol = [r for r in rows if r["ol"] <= 1e-12]
    sep_no_gen = [r for r in zero_ol if r["o1"] > 1e-12]
    none_at_all = [r for r in zero_ol if r["o1"] <= 1e-12]
    print(f"states with O^L = 0: {len(zero_ol)}")
    print(f"  of which O^1 = 0 too (nothing to select)      : {len(none_at_all)}")
    print(f"  of which O^1 > 0 (separates, does not carry)  : {len(sep_no_gen)}")
    print()
    if sep_no_gen:
        print("Those states are NOT uninformative: candidates differ within a column, but the")
        print("winner of one column does not win the next.  That is column-specific noise --")
        print("the same phenomenon rho measures -- and reporting them as 'no selection space'")
        print("would understate the finding.")
        for r in sep_no_gen:
            print(f"  {r['state']}  O^1={r['o1']:.4f}  O^L={r['ol']:.4f}")
    else:
        print("All five are truly flat: no candidate separation on any column.  So the G1")
        print("aggregate is low because most mixed states have nothing to choose between,")
        print("not because candidate differences fail to carry across columns.")

    (HERE / "zero_ol_states.json").write_text(
        json.dumps({"K": K, "rows": rows,
                    "zero_ol": len(zero_ol),
                    "o1_zero_too": len(none_at_all),
                    "separates_no_generalise": len(sep_no_gen)},
                   indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
