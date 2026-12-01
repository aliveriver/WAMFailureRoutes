"""The exclusion rule is untested in the M layer.  Does it fire anywhere?

check_exclusions.py found zero start_contact and zero start_lifted states among the 30 M states, so
the section 5.2 exclusion legitimately removes nothing there and states == states_used is correct
rather than a skipped rule.

But a rule that never fires anywhere is indistinguishable from an unimplemented one.  The M layer
is where the gates live, so its rho values are unaffected either way -- however the S and F layers
feed the weighted overall estimate, and section 5.2 says the exclusions "mainly affect S and F".
If they fire there, the rule is real and the overall estimate uses the reduced subsets.  If they
never fire anywhere in this sample, the rule is inert for this data and the report should say so
plainly instead of implying it was exercised.

This counts the markers across all 70 sampled states, per layer.
"""
import csv
import json
from collections import defaultdict
from pathlib import Path

HERE = Path("/home/Data3/duankaidi/WAMFailureRoutes/headroom_event_chain_20261123/stage1")
EVENTS_CSV = HERE.parent / "stage0" / "events" / "events_r0.csv"


def main():
    protocol = json.loads((HERE / "protocol.json").read_text())
    final = json.loads((HERE / "protocol_final.json").read_text())["configuration"]

    markers = {}
    with EVENTS_CSV.open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            markers[row["state_id"]] = {
                "start_contact": row.get("start_contact") == "1",
                "start_lifted": row.get("start_lifted") == "1",
                "decision_step": row.get("decision_step")}

    print(f"{'layer':6s} {'sampled':>8s} {'start_contact':>14s} {'start_lifted':>13s}")
    totals = defaultdict(int)
    per_layer = {}
    for layer in ("M", "F", "S"):
        states = protocol["order"][layer][: final[f"n_{layer}"]]
        have = [s for s in states if s in markers]
        sc = [s for s in have if markers[s]["start_contact"]]
        sl = [s for s in have if markers[s]["start_lifted"]]
        print(f"{layer:6s} {len(have):8d} {len(sc):14d} {len(sl):13d}")
        per_layer[layer] = {"sampled": len(have), "start_contact": len(sc),
                            "start_lifted": len(sl),
                            "contact_states": sc[:5], "lifted_states": sl[:5]}
        totals["start_contact"] += len(sc)
        totals["start_lifted"] += len(sl)
    print()
    print(f"across all three layers: start_contact {totals['start_contact']}, "
          f"start_lifted {totals['start_lifted']}")
    print()

    if totals["start_contact"] == 0 and totals["start_lifted"] == 0:
        print("Neither exclusion fires anywhere in the 70 sampled states.  So for THIS sample the")
        print("rule is inert: rho_success is never recomputed on a reduced subset, and the")
        print("section 5.2 pairing requirement is vacuous rather than satisfied.")
        print()
        print("That has to be said out loud.  A reader told 'pairing was applied' would assume")
        print("some states were removed and the success rho was recomputed on the rest; a reader")
        print("told nothing would assume the same.  The truth is that no state qualified.")
        print()
        print("Note this is a property of the SAMPLED states, not of the 562.  S layer states at")
        print("late decision steps certainly have the object in hand in the underlying data;")
        print("none of them landed in the first n_S=32 by hash order.")
    else:
        print("At least one exclusion fires, so the pairing rule is exercised for that event and")
        print("the corresponding rho must be read on its reduced state set.")

    (HERE / "exclusion_by_layer.json").write_text(
        json.dumps({"per_layer": per_layer, "totals": dict(totals)},
                   indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
