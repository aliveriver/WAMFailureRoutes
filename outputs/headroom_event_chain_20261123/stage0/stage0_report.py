"""Stage0 reporting: join frozen event table with outcomes and produce the
descriptive tables that section 4.4 step 6 and section 1 require, plus the
prerequisite counts for the G2 inclusion rules.

Reads events_r0.csv and the frozen candidate index. Writes stage0/stage0_results.json.
"""
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
EVENTS = ROOT / "events/events_r0.csv"
CANDIDATES = Path("outputs/libero_spatial_action_consequence_20261116/revision_20261118/"
                  "delivery_20261119/final_audit/candidates.json")
OUT = ROOT / "stage0_results.json"

EVENT_NAMES = ("E_contact", "E_lift", "E_hold", "E_drop")


def main():
    events = list(csv.DictReader(EVENTS.open(encoding="utf-8")))
    index = {row["candidate_id"]: row for row in json.loads(CANDIDATES.read_text(encoding="utf-8"))}

    by_state = defaultdict(list)
    for row in events:
        row["success"] = bool(index[row["candidate_id"]]["success"])
        for name in EVENT_NAMES:
            row[name] = float(row[name])
        by_state[row["state_id"]].append(row)

    def layer(state_rows):
        k = sum(1 for r in state_rows if r["success"])
        if k == 0:
            return "F"
        if k == len(state_rows):
            return "S"
        return "M"

    state_layer = {sid: layer(rows) for sid, rows in by_state.items()}
    result = {"n_candidates": len(events), "n_states": len(by_state),
              "layer_counts": dict(Counter(state_layer.values()))}

    # base rates by layer, r=0
    base = {}
    for name in EVENT_NAMES:
        base[name] = {}
        for lay in ("M", "F", "S"):
            rows = [r for sid, rs in by_state.items() if state_layer[sid] == lay for r in rs]
            base[name][lay] = {"n": len(rows), "rate": sum(r[name] for r in rows) / len(rows)}
    result["event_base_rate_r0"] = base

    # start markers (exclusion counts for L1 / L2)
    exclusion = {}
    for name, marker in (("E_contact", "start_contact"), ("E_lift", "start_lifted")):
        exclusion[name] = {}
        for lay in ("M", "F", "S"):
            states = [sid for sid in by_state if state_layer[sid] == lay]
            hit = [sid for sid in states if by_state[sid][0][marker] == "1"]
            exclusion[name][lay] = {"states": len(states), "excluded": len(hit),
                                    "remaining": len(states) - len(hit)}
    result["start_marker_exclusions_r0"] = exclusion

    # necessary-condition check on r=0: success without event
    necessary = {}
    for name in ("E_contact", "E_lift"):
        needs_lift = name == "E_lift"
        bad = [r for r in events if r["success"] and r[name] == 0 and r["E_lift"] == 0] if needs_lift else \
              [r for r in events if r["success"] and r[name] == 0]
        necessary[name] = {"success_without_event": len(bad),
                           "candidate_ids": [r["candidate_id"] for r in bad][:20]}
    result["necessary_condition_r0"] = necessary

    # E_hold zero share
    zero_hold = [r for r in events if r["E_hold"] == 0]
    result["hold_zero_share"] = {"n": len(zero_hold), "rate": len(zero_hold) / len(events),
                                 "note": "E_contact never occurred" if len(zero_hold) > len(events) / 2 else ""}

    # L4 with E_lift requirement
    drop_with_lift = [r for r in events if r["E_lift"] == 1 and r["E_drop"] == 1]
    result["drop_with_lift_r0"] = {"n": len(drop_with_lift), "rate": len(drop_with_lift) / len(events)}

    # r=0 only single-column O1 per layer (for comparison with 1.735 pp)
    o1 = {}
    for lay in ("M", "F", "S"):
        states = [sid for sid in by_state if state_layer[sid] == lay]
        values = []
        for sid in states:
            rows = by_state[sid]
            values.append(max(r["success"] for r in rows) - sum(r["success"] for r in rows) / len(rows))
        o1[lay] = {"states": len(states), "mean_single_column_o1": sum(values) / len(values) if values else None}
    result["r0_single_column_o1"] = o1

    OUT.write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
