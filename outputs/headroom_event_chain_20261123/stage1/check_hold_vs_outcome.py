"""Failure candidates hold the object LONGER than success candidates.  Really?

check_units_convergence reported e_g(E_hold)=42.4 and e_b(E_hold)=44.4 frames: candidates
that failed at r=0 held for longer than those that succeeded.  That is backwards from the
intuition that a longer grasp is better, and it is worth knowing whether it is real or an
artefact of how E_hold is counted.

E_hold is a DURATION, not a rate.  A candidate that lifts and then spends its remaining
horizon carrying a bowl that never reaches the plate will hold for a long time; a
candidate that succeeds may release early once the goal is met.  Since continuations are
not truncated on success, the successful one keeps running too -- but it has already put
the bowl down.  So a longer hold can mean 'stuck holding' rather than 'grasping well'.

This separates the two: compare hold duration against whether the candidate ever lifted,
and against success, per candidate.
"""
import json
import sys
from collections import defaultdict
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
    full = design["columns_N"]
    design["columns"] = {label: {k: v for k, v in table.items() if k[2] <= 3}
                         for label, table in design["columns"].items()}
    design["columns_N"] = 3

    order = [s for s in A.order_states(design, "M") if s in design["meta"]]
    complete = [s for s in order
                if A.state_matrix(design, "M", "success", s) is not None]
    print(f"states with a complete K=3 grid: {len(complete)}   (K used: 3)")

    # per candidate-column: hold duration, lifted, success
    rows = []
    for s in complete:
        n_c = design["meta"][s]["n_candidates"]
        for c in range(n_c):
            for j in range(1, design["columns_N"] + 1):
                hold = design["columns"]["E_hold"].get((s, c, j))
                lift = design["columns"]["E_lift"].get((s, c, j))
                succ = design["columns"]["success"].get((s, c, j))
                if None in (hold, lift, succ):
                    continue
                rows.append((hold, int(lift), int(succ)))
    print(f"candidate-columns: {len(rows)}")
    print()

    arr = np.asarray(rows, dtype=float)
    hold, lift, succ = arr[:, 0], arr[:, 1], arr[:, 2]

    def describe(mask, name):
        if not mask.any():
            print(f"  {name:34s} n=0")
            return None
        h = hold[mask]
        print(f"  {name:34s} n={int(mask.sum()):3d}  median={np.median(h):6.1f}  "
              f"mean={h.mean():6.1f}")
        return float(np.median(h))

    print("hold duration (frames) by outcome:")
    med_succ = describe(succ == 1, "succeeded")
    med_fail = describe(succ == 0, "failed")
    print()
    print("...but split failure by whether the object was ever lifted:")
    describe((succ == 0) & (lift == 1), "failed, DID lift")
    describe((succ == 0) & (lift == 0), "failed, never lifted")
    print()
    describe((succ == 1) & (lift == 1), "succeeded, lifted")
    describe((succ == 1) & (lift == 0), "succeeded, never lifted (S-layer style)")

    print()
    stuck = (succ == 0) & (lift == 1)
    if stuck.any():
        print(f"failed-but-lifted candidates hold a median of {np.median(hold[stuck]):.1f} "
              f"frames, versus {np.median(hold[(succ == 1) & (lift == 1)]):.1f} for "
              f"succeeded-and-lifted.")
        print("reading: a long hold is compatible with failing -- the gripper keeps the")
        print("object while the task goal is never met.  E_hold therefore does not order")
        print("candidates the way success does, which is worth stating before anyone")
        print("reads its rho as a quality signal.")

    out = {"states": len(complete), "cells": len(rows),
           "median_hold_success": med_succ, "median_hold_failure": med_fail,
           "n_failed_lifted": int(stuck.sum()),
           "median_hold_failed_lifted":
               (float(np.median(hold[stuck])) if stuck.any() else None)}
    (HERE / "hold_vs_outcome.json").write_text(
        json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
