"""Which statistic is None on the resampled states?"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path("/home/Data3/duankaidi/WAMFailureRoutes/headroom_event_chain_20261123/stage1")
sys.path.insert(0, str(HERE))
import analysis as A  # noqa: E402
import run_analysis as R  # noqa: E402

proto = json.loads((HERE / "protocol.json").read_text())
design, _ = R.build(HERE, proto, str(HERE.parent / "stage0/candidates.json"),
                    str(HERE.parent / "stage0/events/initial_heights.json"))
states = [s for s in A.order_states(design, "M") if s in design["meta"]]

rng = np.random.default_rng(A.BOOTSTRAP_SEED)
drawn = A.stratified_bootstrap_indices(design, "M", rng, states)
print("drawn states:", len(drawn), "unique:", len(set(drawn)))
print("in meta:", sum(1 for s in drawn if s in design["meta"]))

for label in ("success",) + A.EVENTS:
    pooled = A.pooled_rank_correlation(design, "M", label, drawn)
    print(f"  rank {label:10s} rho={pooled['rho_rank']} states={pooled['states_used']}")

for label in A.EVENTS:
    sel = A.delta_selection(design, "M", label, drawn,
                            direction=(-1 if label == "E_drop" else 1))
    print(f"  sel  {label:10s} delta={sel['delta_sel']} states={sel['states_used']}")

# how many states survive per statistic on the FULL set?
print("\nfull-set states_used:")
for label in ("success",) + A.EVENTS:
    print("  rank", label, A.pooled_rank_correlation(design, "M", label, states)["states_used"])
