"""Is a longer hold actually associated with success?  Sign, not magnitude.

The previous round established that a long grasp is compatible with failure -- candidates
that failed but did lift hold a median of 41 frames against 48 for successes.  That already
suggests E_hold does not order candidates by success, but a median comparison per cell is
not the same as the rank correlation section 5.3 makes the primary evidence for 'is the
event better at choosing'.

This computes the within-state rank correlation of each event score against the remaining
columns' success mean, on the K=3 grid that is complete for the 8 pilot states.  Small
sample, so it is a sign check only; the magnitude belongs to the full run.

E_drop gets direction=-1, as section 5.2 requires.
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path("/home/Data3/duankaidi/WAMFailureRoutes/headroom_event_chain_20261123/stage1")
sys.path.insert(0, str(HERE))
import analysis as A  # noqa: E402
import run_analysis as R  # noqa: E402


def main():
    protocol = json.loads((HERE / "protocol.json").read_text())
    design, info = R.build(HERE, protocol,
                           str(HERE.parent / "stage0" / "candidates.json"),
                           str(HERE.parent / "stage0" / "events" / "initial_heights.json"))
    design["columns"] = {label: {k: v for k, v in table.items() if k[2] <= 3}
                         for label, table in design["columns"].items()}
    design["columns_N"] = 3

    states = [s for s in A.order_states(design, "M") if s in design["meta"]]
    complete = [s for s in states
                if all(A.state_matrix(design, "M", label, s) is not None
                       for label in ("success",) + A.EVENTS)]
    print(f"states with complete K=3 grid: {len(complete)}")
    print()

    def direction(label):
        return -1 if label == "E_drop" else 1

    print(f"{'label':10s} {'rho_rank':>9s} {'tau_b':>8s} {'states':>7s}")
    out = {}
    for label in ("success",) + A.EVENTS:
        r = A.pooled_rank_correlation(design, "M", label, complete,
                                      direction=direction(label))
        rho = r.get("rho_rank")
        tau = r.get("tau_b")
        used = r.get("states_used")
        out[label] = {"rho_rank": rho, "tau_b": tau, "states_used": used}
        fr = "None" if rho is None else f"{rho:+.3f}"
        ft = "None" if tau is None else f"{tau:+.3f}"
        print(f"{label:10s} {fr:>9s} {ft:>8s} {str(used):>7s}")

    succ = out["success"]["rho_rank"]
    print()
    print("difference against success (section 5.3's secondary endpoint):")
    for label in A.EVENTS:
        rho = out[label]["rho_rank"]
        if rho is None or succ is None:
            print(f"  {label:10s} not computable")
            continue
        d = rho - succ
        print(f"  {label:10s} {d:+.3f}   "
              f"{'better than success' if d > 0 else 'NOT better than success'}")

    print()
    print("sign check only: 8 states, K=3.  The point of interest is whether E_hold")
    print("comes out below success, which is what the median comparison implied.")

    (HERE / "rank_sign_check.json").write_text(
        json.dumps(out, indent=1, ensure_ascii=False, default=float) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
