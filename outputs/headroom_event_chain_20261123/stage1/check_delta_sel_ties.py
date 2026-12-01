"""E_contact's delta_sel is exactly -gain_success, meaning gain_event is exactly 0.

delta_sel(E_contact) = -0.0575 and gain_success = +0.0575, so gain_event = 0.0000 exactly.  An
exactly-zero gain is suspicious in a way a small gain is not: it usually means the event score
could not break a tie, so every selection was the average over all tied candidates -- which gives
exactly the mean success rate, i.e. exactly zero gain.

E_contact is the saturated event (base rate 0.998, zero effective states), so near-total ties are
plausible.  But "plausible" is the same reasoning that has been wrong repeatedly in this session,
so this checks it directly: count how often the event score is constant across candidates within a
state, on the columns that enter delta_sel.

If the event is constant within every state, delta_sel for it is not a measurement of the event's
usefulness at all -- it is the arithmetic consequence of "no information".  That has to be said in
the report, because a reader comparing -0.0575 against the available space of 0.063 would conclude
the event actively hurts selection.
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path("/home/Data3/duankaidi/WAMFailureRoutes/headroom_event_chain_20261123/stage1")
sys.path.insert(0, str(HERE))
import run_analysis as R  # noqa: E402

MANIFEST = ("/home/Data3/duankaidi/WAMFailureRoutes/libero_spatial_action_consequence_20261116"
            "/revision_20261118/delivery_20261119/final_audit/candidates.json")
EVENTS = ("E_contact", "E_lift", "E_hold", "E_drop")


def main():
    protocol = json.loads((HERE / "protocol.json").read_text())
    design, info = R.build(HERE, protocol, MANIFEST,
                           str(HERE.parent / "stage0" / "events" / "initial_heights.json"))
    n_m = json.loads((HERE / "protocol_final.json").read_text())["configuration"]["n_M"]
    states = [s for s in protocol["order"]["M"][:n_m] if s in design["meta"]]
    K = design["columns_N"]
    results = json.loads((HERE / "dryrun_results.json").read_text())["M"]
    print(f"K={K}")
    print()

    print(f"{'event':11s} {'states':>6s} {'flat-in-all':>12s} {'flat-in-any':>12s} "
          f"{'delta_sel':>10s}")
    rows = []
    for lab in EVENTS:
        flat_all = flat_any = total = 0
        for s in states:
            n_c = design["meta"][s].get("n_candidates") or 4
            cols = []
            for j in range(1, K + 1):
                vals = [design["columns"].get(lab, {}).get((s, c, j)) for c in range(n_c)]
                if any(v is None for v in vals):
                    cols = None
                    break
                cols.append(vals)
            if not cols:
                continue
            total += 1
            flats = [len(set(v)) == 1 for v in cols]
            if all(flats):
                flat_all += 1
            if any(flats):
                flat_any += 1
        ds = (results.get("delta_selection") or {}).get(lab, {}).get("delta_sel")
        print(f"{lab:11s} {total:6d} {flat_all:12d} {flat_any:12d} "
              f"{('%.4f' % ds) if ds is not None else '-':>10s}")
        rows.append({"label": lab, "states": total, "flat_in_all_columns": flat_all,
                     "flat_in_some_column": flat_any, "delta_sel": ds})

    print()
    sat = [r for r in rows if r["label"] == "E_contact"]
    if sat and sat[0]["flat_in_all_columns"] == sat[0]["states"]:
        print("E_contact's score is constant across candidates in EVERY state and EVERY column.")
        print("So its delta_sel = -gain_success is not a finding about the event's usefulness:")
        print("with no separation the tie rule averages over all candidates, which reproduces the")
        print("mean success rate exactly, giving gain 0 by construction.")
        print()
        print("The report must not present -0.0575 beside an available space of 0.063 without")
        print("saying this, or a reader will conclude the event actively degrades selection.")
    else:
        print("E_contact is not flat everywhere, so its delta_sel is a measurement rather than a")
        print("tie-rule artefact.")

    (HERE / "delta_sel_ties.json").write_text(
        json.dumps({"K": K, "rows": rows}, indent=1, ensure_ascii=False) + "\n",
        encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
