"""How many M-layer states does the start-flag exclusion remove? (gate-critical)

§5.2 excludes states that already satisfy E_contact (for L1) or E_lift (for L2) at the
branch point, and its pairing rule then re-computes rho_success on the SAME reduced
subset.  §5.2 also predicts the exclusion mostly hits S and F, because the M layer sits
at decision_step <= 64 where the gripper has usually not grabbed the object yet.

This checks the prediction, since M is where G2 is decided: if the exclusion were large
there, the paired subset could fall under the 10-state floor and the event would become
untestable for a reason that has nothing to do with its stability.
"""
import csv
import json
import sys
from collections import Counter
from pathlib import Path

EVENTS_DIR = Path("/home/Data3/duankaidi/WAMFailureRoutes/headroom_event_chain_20261123"
                  "/stage0/events")
MANIFEST = Path("/home/Data3/duankaidi/WAMFailureRoutes/libero_spatial_action_consequence_20261116"
                "/revision_20261118/delivery_20261119/final_audit/candidates.json")
HERE = Path("/home/Data3/duankaidi/WAMFailureRoutes/headroom_event_chain_20261123/stage1")


def main():
    index = json.loads(MANIFEST.read_text())
    k_of, n_of = Counter(), Counter()
    for row in index:
        n_of[row["state_id"]] += 1
        k_of[row["state_id"]] += int(row["success"])

    def layer(s):
        if k_of[s] == n_of[s]:
            return "S"
        return "F" if k_of[s] == 0 else "M"

    protocol = json.loads((HERE / "protocol.json").read_text())
    final = json.loads((HERE / "protocol_final.json").read_text())["configuration"]
    n_h = {"M": final["n_M"], "F": final["n_F"], "S": final["n_S"]}
    selected = {l: protocol["order"][l][:n_h[l]] for l in ("M", "F", "S")}

    rows = list(csv.DictReader((EVENTS_DIR / "events_r0.csv").open(encoding="utf-8")))
    by_state = {}
    for row in rows:
        by_state.setdefault(row["state_id"], {})[row["candidate_id"]] = row

    print(f"{'event':10s} {'layer':6s} {'selected':>8s} {'excluded':>9s} {'remaining':>10s}")
    out = {}
    for key, flag in (("E_contact", "start_contact"), ("E_lift", "start_lifted")):
        out[key] = {}
        for layer in ("M", "F", "S"):
            states = selected[layer]
            excluded = 0
            for s in states:
                cands = by_state.get(s, {})
                if not cands:
                    continue
                # a state is excluded if ANY candidate is flagged at the branch point,
                # because events.py writes the flag per candidate
                if any(int(float(r[flag])) == 1 for r in cands.values()):
                    excluded += 1
            remaining = len(states) - excluded
            out[key][layer] = {"selected": len(states), "excluded": excluded,
                               "remaining": remaining}
            print(f"{key:10s} {layer:6s} {len(states):8d} {excluded:9d} {remaining:10d}")

    print()
    m_contact = out["E_contact"]["M"]
    m_lift = out["E_lift"]["M"]
    print(f"M layer after exclusion -- E_contact: {m_contact['remaining']} states, "
          f"E_lift: {m_lift['remaining']} states  (floor is 10)")
    ok = m_contact["remaining"] >= 10 and m_lift["remaining"] >= 10
    print(f"both stay above the 10-state floor: {ok}")
    print()
    print("section 5.2 predicted the exclusion would mostly hit S and F; the M column")
    print("above is the one that decides whether G2 can test L1 and L2 at all.")

    (HERE / "start_flag_exclusion.json").write_text(
        json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
