"""Step 6 of section 4.4: how many states have within-state variation in the
block-internal version of each event (r=0 only, non-development sources).

Writes nothing; prints JSON.
"""
import csv
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EVENTS = ROOT / "events/events_r0.csv"


def main():
    rows = list(csv.DictReader(EVENTS.open(encoding="utf-8")))
    by_state = defaultdict(list)
    for row in rows:
        by_state[row["state_id"]].append(row)

    def nondev(state_rows):
        return state_rows[0]["partition"] != "development"

    report = {"n_states_total": len(by_state),
              "n_states_nondevelopment": sum(1 for s in by_state.values() if nondev(s)),
              "events": {}}
    for name in ("E_contact", "E_lift", "E_hold", "E_drop"):
        column = "in_block_" + name
        varies_all, varies_nondev = [], []
        for state_id, state_rows in by_state.items():
            values = {row[column] for row in state_rows}
            if len(values) > 1:
                varies_all.append(state_id)
                if nondev(state_rows):
                    varies_nondev.append(state_id)
        report["events"][name] = {
            "states_with_variation_all": len(varies_all),
            "states_with_variation_nondevelopment": len(varies_nondev),
            "state_ids_nondevelopment": sorted(varies_nondev),
        }
    print(json.dumps(report, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
