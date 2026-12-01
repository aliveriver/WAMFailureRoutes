"""Diagnose the two surprises in the r=0 event table:
  (a) successes whose E_lift is 0 under the episode-initial baseline;
  (b) successes whose E_contact is 0 (both-finger requirement).
Prints task/partition breakdowns and the z statistics of the affected rows.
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
    heights = json.loads((ROOT / "events/initial_heights.json").read_text())["heights"]
    for row in events:
        row["success"] = bool(index[row["candidate_id"]]["success"])
        row["z_initial"] = heights[row["source_group"]]

    miss_lift = [r for r in events if r["success"] and r["E_lift"] == "0"]
    print("== successes without E_lift:", len(miss_lift))
    print("by task:")
    for task, count in Counter(r["task"] for r in miss_lift).most_common():
        print(f"  {count:4d}  z_initial_median={sorted(float(x['z_initial']) for x in miss_lift if x['task'] == task)[len([x for x in miss_lift if x['task']==task])//2]:.3f}  {task[:70]}")
    print("by decision_step:", dict(sorted(Counter(int(r["decision_step"]) for r in miss_lift).items())))
    print("start_lifted share:", Counter(r["start_lifted"] for r in miss_lift))
    dz = [float(r["max_z_above_initial_m"]) for r in miss_lift]
    dz.sort()
    print(f"max_z_above_initial: min={dz[0]:+.4f} median={dz[len(dz)//2]:+.4f} max={dz[-1]:+.4f}")

    print("\n== per-task success counts and success-without-lift share")
    tot = Counter(r["task"] for r in events if r["success"])
    for task in sorted(tot):
        print(f"  {miss_lift and sum(1 for r in miss_lift if r['task'] == task) or 0:4d}/{tot[task]:4d}  {task}")

    miss_contact = [r for r in events if r["success"] and r["E_contact"] == "0"]
    print("\n== successes without E_contact:", len(miss_contact))
    for r in miss_contact:
        print(f"  {r['candidate_id']} task={r['task'][:40]} step={r['decision_step']} "
              f"longest_contact_run={r['longest_contact_run']} start_contact={r['start_contact']} "
              f"n_contact_runs={r['n_contact_runs']}")


if __name__ == "__main__":
    main()
