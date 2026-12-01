"""How can E_drop's rank difference be -1.540 when Spearman lives in [-1, 1]?

The difference of two Spearman correlations is bounded by 2 in magnitude, so -1.540 is
admissible arithmetically.  But it implies a state where success ranks candidates almost
perfectly and E_drop reverses it almost perfectly -- with four candidates and one included
state, that is a single pair of numbers, not a distribution.  A reader would reasonably ask
whether it is a real measurement or an artefact of averaging over one state.

This prints, for each event, the per-state rank correlations behind the pooled value, so the
number can be traced rather than trusted.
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


def main():
    protocol = json.loads((HERE / "protocol.json").read_text())
    design, _ = R.build(HERE, protocol, MANIFEST,
                        str(HERE.parent / "stage0" / "events" / "initial_heights.json"))
    final = json.loads((HERE / "protocol_final.json").read_text())["configuration"]
    states = [s for s in protocol["order"]["M"][: final["n_M"]] if s in design["meta"]]

    for label in ("success",) + A.EVENTS:
        rows = []
        for s in states:
            matrix = A.state_matrix(design, "M", "success", s)
            if matrix is None:
                continue
            out = A.state_rank_correlation(design, "M", label, s)
            if out is None:
                continue
            rho, tau = out
            if rho is None:
                continue
            rows.append((s, rho, tau))
        vals = [r for _, r, _ in rows]
        mean = float(np.mean(vals)) if vals else None
        print(f"{label:11s} states={len(rows):2d}  mean rho={mean}  "
              f"values={[round(v, 3) for v in vals]}")
        if len(rows) <= 6:
            for s, r, t in rows:
                print(f"    {s[:24]} rho={r:+.4f} tau={t:+.4f}")

    print()
    # the specific claim: E_drop minus success
    def pooled(label):
        vals = []
        for s in states:
            if A.state_matrix(design, "M", "success", s) is None:
                continue
            out = A.state_rank_correlation(design, "M", label, s)
            if out is None or out[0] is None:
                continue
            vals.append((s, out[0]))
        return vals

    d = pooled("E_drop")
    print(f"E_drop included states: {[(s[:20], round(v, 3)) for s, v in d]}")
    if len(d) == 1:
        print()
        print("E_drop's 'difference' rests on ONE state.  It is that state's two")
        print("correlations subtracted, not a sample of states.  Reporting it beside")
        print("success (4 states) invites reading it as a comparable quantity.")
        print("Section 5.7 requires >= 10 effective states before an event may enter a")
        print("test; this table is descriptive only, and at n=1 it should be labelled")
        print("as a single-state observation.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
