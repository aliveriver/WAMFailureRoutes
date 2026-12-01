"""Diagnose why the paired bootstrap intervals came back empty."""
import json
import sys
from pathlib import Path

HERE = Path("/home/Data3/duankaidi/WAMFailureRoutes/headroom_event_chain_20261123/stage1")
sys.path.insert(0, str(HERE))
import analysis as A  # noqa: E402
import run_analysis as R  # noqa: E402

proto = json.loads((HERE / "protocol.json").read_text())
design, info = R.build(HERE, proto, str(HERE.parent / "stage0/candidates.json"),
                       str(HERE.parent / "stage0/events/initial_heights.json"))
states = [s for s in A.order_states(design, "M") if s in design["meta"]]
print("M states:", len(states))

# one direct call, no exception swallowing
try:
    value = A.delta_selection(design, "M", "E_lift", states, direction=1)
    print("delta_selection E_lift:", json.dumps(value, default=float))
except Exception as error:                                    # noqa: BLE001
    print("delta_selection raised:", repr(error))

try:
    series = A.horseshoe_free_bootstrap(
        design, "M", {"rank_success": lambda d: A.pooled_rank_correlation(
            design, "M", "success", d)["rho_rank"]}, n=10)
    arr = series["rank_success"]
    print("bootstrap ok, n =", len(arr), "valid =", int((~__import__("numpy").isnan(arr)).sum()))
except Exception as error:                                    # noqa: BLE001
    print("bootstrap raised:", repr(error))

out = R.rank_intervals(design, "M", states, n_boot=20)
print("rank_intervals:", json.dumps(out, indent=1, default=float)[:1200])
