"""Section 5.2 requires reporting how many states each event's exclusion rule removed.

The rule: states whose branch point already satisfies E_contact are dropped for L1; states already
lifted are dropped for L2.  Section 5.2 says the dropped count must be reported separately, and
that if fewer than 10 M states survive an event is "not estimable in M" and stays out of the Holm
family.

results.json carries states and states_used for each label and they are EQUAL for every label
(8 and 8).  That is either because the exclusions happen not to bite in the M layer -- plausible,
since M states sit at decision_step <= 64 where nothing has been picked up yet -- or because the
exclusion is not being applied at all.  Those two are indistinguishable from the file, and one of
them is a bug.

So this counts the start markers directly on the M layer and reports, per event, how many states
would be dropped and whether the survivor count still clears 10.
"""
import csv
import json
import sys
from pathlib import Path

HERE = Path("/home/Data3/duankaidi/WAMFailureRoutes/headroom_event_chain_20261123/stage1")
sys.path.insert(0, str(HERE))
import run_analysis as R  # noqa: E402

MANIFEST = ("/home/Data3/duankaidi/WAMFailureRoutes/libero_spatial_action_consequence_20261116"
            "/revision_20261118/delivery_20261119/final_audit/candidates.json")
EVENTS_CSV = HERE.parent / "stage0" / "events" / "events_r0.csv"


def main():
    protocol = json.loads((HERE / "protocol.json").read_text())
    design, info = R.build(HERE, protocol, MANIFEST,
                           str(HERE.parent / "stage0" / "events" / "initial_heights.json"))
    n_m = json.loads((HERE / "protocol_final.json").read_text())["configuration"]["n_M"]
    m_states = [s for s in protocol["order"]["M"][:n_m] if s in design["meta"]]

    markers = {}
    with EVENTS_CSV.open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            markers[row["state_id"]] = {
                "start_contact": row.get("start_contact") == "1",
                "start_lifted": row.get("start_lifted") == "1"}
    print(f"M layer: {len(m_states)} states; markers found for "
          f"{sum(1 for s in m_states if s in markers)}")
    print()

    sc = [s for s in m_states if markers.get(s, {}).get("start_contact")]
    sl = [s for s in m_states if markers.get(s, {}).get("start_lifted")]
    print(f"start_contact states in M: {len(sc)}")
    for s in sc:
        print(f"  {s}  decision_step={design['meta'][s].get('decision_step')}")
    print(f"start_lifted  states in M: {len(sl)}")
    for s in sl:
        print(f"  {s}  decision_step={design['meta'][s].get('decision_step')}")
    print()

    print(f"{'event':11s} {'rule':>16s} {'dropped':>8s} {'survivors':>10s} {'>=10?':>6s}")
    rows = []
    for lab, rule, drop in (("E_contact", "start_contact", sc),
                            ("E_lift", "start_lifted", sl),
                            ("E_hold", "none", []),
                            ("E_drop", "none", [])):
        survivors = len(m_states) - len(drop)
        print(f"{lab:11s} {rule:>16s} {len(drop):8d} {survivors:10d} "
              f"{'yes' if survivors >= 10 else 'NO':>6s}")
        rows.append({"label": lab, "rule": rule, "dropped": len(drop),
                     "survivors": survivors})
    print()
    if not sc and not sl:
        print("Neither exclusion fires in the M layer, which is consistent with every M state")
        print("sitting at decision_step <= 64 before anything is grasped.  So states == states_used")
        print("is CORRECT here, not a sign the rule was skipped.")
        print()
        print("That also means the exclusion rule is untested on this layer: it cannot be")
        print("distinguished from no rule at all by M-layer data alone.  The check that it is")
        print("implemented lives in check_pairing_both_sides.py, which builds a fixture where")
        print("the rule must fire.")
    else:
        print("At least one exclusion fires, so states_used should be lower than states for that")
        print("event.  If results.json shows them equal, the rule is not being applied and every")
        print("rho for that event is computed on the wrong state set.")

    (HERE / "exclusion_counts.json").write_text(
        json.dumps({"M_states": len(m_states), "start_contact": sc, "start_lifted": sl,
                    "rows": rows}, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
