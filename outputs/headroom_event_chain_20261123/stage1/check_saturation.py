"""Is E_lift's low effective-state count saturation, or genuine candidate dominance?

Two explanations give the same symptom (few states with MS_c > MS_r) and mean opposite things:

  saturation -- E_lift is near-constant within states, so there is nothing for candidates to
                differ on.  Then the floor is unreachable for a trivial reason and the event
                is simply uninformative here.
  dominance  -- candidates really do differ, but the residual is larger, so the candidate
                effect does not stand out.  Then the layer is noisy, not saturated.

The distinction matters because section 1's third branch asks whether the M layer is dominated
by deterministic candidate effects, and saturation would make that question moot rather than
answered.  This prints the within-state spread of E_lift so the two can be told apart.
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

    for label in ("success", "E_lift", "E_hold", "E_drop"):
        cells, per_state = [], []
        constants = 0
        for s in states:
            m = A.state_matrix(design, "M", label, s)
            if m is None:
                continue
            cells.extend(m.ravel().tolist())
            spread = float(m.mean(axis=0).max() - m.mean(axis=0).min())
            per_state.append(spread)
            if spread == 0:
                constants += 1
        if not cells:
            continue
        arr = np.array(cells)
        print(f"{label}")
        print(f"  cells: {len(arr)}   mean {arr.mean():.4f}   "
              f"share at 1.0: {(arr == 1).mean():.4f}   share at 0: {(arr == 0).mean():.4f}")
        print(f"  states with zero candidate spread (identical candidates): "
              f"{constants} of {len(per_state)}")
        if per_state:
            print(f"  per-state candidate-mean spread: median {np.median(per_state):.4f}  "
                  f"max {max(per_state):.4f}  positive in "
                  f"{sum(1 for p in per_state if p > 0)} of {len(per_state)}")
        print()

    print("Reading: if E_lift's cells are almost all 1.0 AND most states show zero candidate")
    print("spread, the low effective count is saturation -- nearly every candidate achieves the")
    print("event every time, so there is no candidate variation to detect.  If the cells are")
    print("mixed and spreads are positive in most states, the candidates do differ and the low")
    print("count reflects residual noise instead.")

    out = {}
    for label in ("success", "E_lift", "E_hold", "E_drop"):
        cells, per_state = [], []
        for s in states:
            m = A.state_matrix(design, "M", label, s)
            if m is None:
                continue
            cells.extend(m.ravel().tolist())
            per_state.append(float(m.mean(axis=0).max() - m.mean(axis=0).min()))
        if cells:
            arr = np.array(cells)
            out[label] = {"mean": float(arr.mean()),
                          "share_one": float((arr == 1).mean()),
                          "zero_spread_states": sum(1 for p in per_state if p == 0),
                          "states": len(per_state)}
    (HERE / "saturation_check.json").write_text(
        json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
