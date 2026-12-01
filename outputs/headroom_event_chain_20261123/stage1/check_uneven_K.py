"""When K is not uniform, does the estimator skip the short states or mis-scale them?

r=1..3 cover only the 20 pilot states while r=4..8 cover all 70, so at the frozen K=8
the M layer has 20 states with 8 columns and 50 with 5.  Section 5.3 divides MS_r by
(K_c-1)(K-1) where K belongs to the state, so a state with 5 columns must be normalised
by 4, not 7.

state_matrix returns None as soon as any cell of the (candidate x K) grid is missing,
which means a short state is dropped rather than silently mis-scaled.  Two things then
have to hold and are checked here:
  1. pooled_components really skips those states and renormalises its weights over the
     ones it kept, instead of dividing by the declared n_M anyway;
  2. the effective sample size is reported honestly, since dropping 50 of 30 states
     would be a different measurement, not a smaller one.

Until r=8 finishes no M state has all 8 columns, so this is expected to report a very
small effective n.  That is the point: see it now, not after the last file lands.
"""
import json
import sys
from collections import Counter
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
    declared = design["columns_N"]
    print(f"declared K = {declared}")

    for layer in ("M", "F", "S"):
        states = [s for s in A.order_states(design, layer) if s in design["meta"]]
        usable, widths = [], Counter()
        for s in states:
            m = A.state_matrix(design, layer, "success", s)
            if m is None:
                continue
            usable.append(s)
            widths[m.shape[1]] += 1
        print(f"\n{layer}: {len(states)} states, {len(usable)} usable at K={declared}, "
              f"matrix widths {dict(sorted(widths.items()))}")
        if not usable:
            continue

        comp = A.pooled_components(design, layer, "success", states)
        # weights default to 1/len(states) over the FULL list; check what it actually used
        print(f"  pooled_components states_used = {comp['states_used']} of {len(states)}")
        print(f"  rho={comp['rho']} sigma2_c={comp['sigma2_c']:.5f} sigma2_r={comp['sigma2_r']:.5f}")
        if comp["states_used"] != len(usable):
            print("  WARNING: states_used disagrees with the number of usable matrices")

        # per-state K normalisation: what a 5-column state would get vs 8
        sample = usable[0]
        m = A.state_matrix(design, layer, "success", sample)
        c = A.state_components(m)
        K_real = m.shape[1]
        print(f"  sample state K_real={K_real}, MS_r={c['MS_r']:.5f}; "
              f"if normalised by K={declared} instead of {K_real} the variance would shrink "
              f"by {(K_real - 1) / (declared - 1):.3f}x")

    print("\nreading analysis.pooled_components to confirm the weight handling:")
    source = (HERE / "analysis.py").read_text().splitlines()
    for i, line in enumerate(source):
        if line.startswith("def pooled_components"):
            for j in range(i, min(i + 30, len(source))):
                print(f"  {j + 1}: {source[j]}")
            break
    return 0


if __name__ == "__main__":
    sys.exit(main())
