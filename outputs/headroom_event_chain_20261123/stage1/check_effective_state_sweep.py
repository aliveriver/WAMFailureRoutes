"""Will the effective-state floor of 10 ever be met at K=8?

Precondition (a) needs 10 states with MS_c - MS_r > 0.  On the current tree that count is 2
for E_lift and 7 for E_hold, computed at K=6.  Whether the frozen K=8 clears the floor is not
obvious: MS_r = SS_r / ((K_c-1)(K-1)) shrinks as K grows while MS_c = SS_c/(K_c-1) depends only
on the candidate means, so raising K makes the inequality easier to satisfy.  More columns
therefore means MORE effective states, and the question is whether the trend reaches 10.

This recomputes the count at K = 3, 4, 5, 6 using only the first K columns, which is exactly
how the analysis truncates.  The trend is then extrapolated to K=8 with a straight line, and
that extrapolation is labelled as such -- it is not a measurement of K=8.
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path("/home/Data3/duankaidi/WAMFailureRoutes/headroom_event_chain_20261123/stage1")
sys.path.insert(0, str(HERE))
import analysis as A  # noqa: E402
import run_analysis as R  # noqa: E402

MANIFEST = ("/home/Data3/duankaidi/WAMFailureRoutes/libero_spatial_action_consequence_20261116"
            "/revision_20261118/delivery_20261119/final_audit/candidates.json")


def effective_at(design, layer, label, states, k):
    """Effective states using only the first k columns, matching how the analysis truncates."""
    n = 0
    for s in states:
        m = A.state_matrix(design, layer, label, s)
        if m is None or m.shape[1] < k:
            continue
        comp = A.state_components(m[:, :k])
        if comp["MS_c"] - comp["MS_r"] > 0:
            n += 1
    return n


def main():
    protocol = json.loads((HERE / "protocol.json").read_text())
    design, _ = R.build(HERE, protocol, MANIFEST,
                        str(HERE.parent / "stage0" / "events" / "initial_heights.json"))
    final = json.loads((HERE / "protocol_final.json").read_text())["configuration"]
    states = [s for s in protocol["order"]["M"][: final["n_M"]] if s in design["meta"]]

    available = design["columns_N"]
    grid = [k for k in (3, 4, 5, 6, 7, 8) if k <= max(available, 8)]
    labels = ("success",) + A.EVENTS

    print(f"columns on disk: {available}; frozen K = {final['K']}")
    print()
    header = f"{'label':11s}" + "".join(f"{'K=' + str(k):>7s}" for k in grid)
    print(header)
    rows = {}
    for label in labels:
        vals = []
        for k in grid:
            if k > available:
                vals.append(None)
            else:
                vals.append(effective_at(design, "M", label, states, k))
        rows[label] = vals
        cells = "".join(f"{('-' if v is None else str(v)):>7s}" for v in vals)
        print(f"{label:11s}{cells}")

    print()
    print(f"floor required by precondition (a): 10")
    print()
    print("Does the trend reach 10 by K=8?  A straight-line extrapolation from the observed")
    print("points, labelled as extrapolation -- the K=8 columns are not measured yet:")
    print()
    for label in labels:
        pairs = [(k, v) for k, v in zip(grid, rows[label]) if v is not None]
        if len(pairs) < 2:
            print(f"  {label:11s} too few points")
            continue
        ks = np.array([p[0] for p in pairs], dtype=float)
        vs = np.array([p[1] for p in pairs], dtype=float)
        slope, intercept = np.polyfit(ks, vs, 1)
        pred8 = slope * 8 + intercept
        ever = "plausible" if pred8 >= 10 else "NOT plausible"
        print(f"  {label:11s} slope {slope:+.2f}/column  predicted at K=8: {pred8:.1f}  "
              f"clearing 10 is {ever}")
        # how many columns would it take, if the slope is positive
        if slope > 0:
            need = (10 - intercept) / slope
            print(f"              reaching 10 would need K ~ {need:.1f}")

    print()
    print("Caution on the extrapolation: the count is bounded by the 30 M states and by how")
    print("many have complete grids, so it cannot grow without limit, and the slope is")
    print("estimated from at most four points.  A negative answer is therefore suggestive,")
    print("not conclusive; only the K=8 measurement settles it.")

    out = {"grid": grid, "rows": {k: v for k, v in rows.items()},
           "floor": 10, "columns_on_disk": available, "frozen_K": final["K"]}
    (HERE / "effective_state_sweep.json").write_text(
        json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
