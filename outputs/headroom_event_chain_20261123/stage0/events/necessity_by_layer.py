"""Layer-resolved necessity check for L1/L2 at r=0, plus the branch-start
success question (late branch points whose success may pre-date the branch).

    python outputs/headroom_event_chain_20261123/stage0/events/necessity_by_layer.py
"""
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EVENTS = ROOT / "events/events_r0.csv"
CANDIDATES = Path("outputs/libero_spatial_action_consequence_20261116/revision_20261118/"
                  "delivery_20261119/final_audit/candidates.json")


def main():
    events = list(csv.DictReader(EVENTS.open(encoding="utf-8")))
    index = {row["candidate_id"]: row for row in json.loads(CANDIDATES.read_text(encoding="utf-8"))}
    by_state = defaultdict(list)
    for row in events:
        row["success"] = bool(index[row["candidate_id"]]["success"])
        by_state[row["state_id"]].append(row)

    def layer(rows):
        k = sum(1 for r in rows if r["success"])
        return "F" if k == 0 else ("S" if k == len(rows) else "M")

    print("== successes without the event, by layer and event ==")
    for name in ("E_contact", "E_lift"):
        table = Counter()
        for sid, rows in by_state.items():
            lay = layer(rows)
            for r in rows:
                if r["success"] and r[name] == "0":
                    table[lay] += 1
        print(f"{name}: {dict(table)}")

    print("\n== M layer detail ==")
    m_states = [sid for sid, rows in by_state.items() if layer(rows) == "M"]
    print("M states", len(m_states), "decision steps", dict(sorted(Counter(by_state[s][0]["decision_step"] for s in m_states).items())))
    for name in ("E_contact", "E_lift", "E_drop"):
        succ = [r for s in m_states for r in by_state[s] if r["success"]]
        miss = [r for r in succ if r[name] == "0"]
        print(f"  {name}: successes={len(succ)} without_event={len(miss)}")
    hold = [r for s in m_states for r in by_state[s]]
    print("  E_hold: zero candidates =", sum(1 for r in hold if r["E_hold"] == "0"), "/", len(hold))

    print("\n== late-branch success without lift: could success pre-date the branch? ==")
    print("prefix contract: replay_start raises if env.check_success() at branch start,")
    print("so these branches start unsuccessful; the object must reach the plate after the branch.")
    print("decision_step distribution of all candidates with success and E_lift=0:",
          dict(sorted(Counter(int(r["decision_step"]) for r in events
                              if r["success"] and r["E_lift"] == "0").items())))
    print("same, restricted to max_z_above_initial < 0 (object never rose above its initial z):",
          dict(sorted(Counter(int(r["decision_step"]) for r in events
                              if r["success"] and r["E_lift"] == "0"
                              and float(r["max_z_above_initial_m"]) < 0).items())))


if __name__ == "__main__":
    main()
