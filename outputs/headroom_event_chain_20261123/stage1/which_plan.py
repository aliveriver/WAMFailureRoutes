"""Which protocol hash reproduces the recorded candidate_id?

candidate_key = "candidate_" + digest([protocol_sha, task, group, step, slot, proposal_seed])[:32]
proposal_seed = int(digest([protocol_seed, group, step, slot])[:8], 16)
"""
import hashlib
import json
from pathlib import Path

CANDIDATES = Path("/home/Data3/duankaidi/WAMFailureRoutes/headroom_event_chain_20261123/"
                  "stage0/candidates.json")
PLANS = Path("/home/duankaidi/expierence/WAMFailureRoutes/plans")
DATA_ROOT = Path("/home/Data3/duankaidi/WAMFailureRoutes/libero_spatial_action_consequence_20261116")


def digest(value):
    text = json.dumps(value, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode()).hexdigest()


def seed_for(protocol_seed, group, step, slot):
    return int(digest([protocol_seed, group, step, slot])[:8], 16)


def candidate_key(protocol_sha, task, group, step, slot, seed):
    return "candidate_" + digest([protocol_sha, task, group, step, slot, seed])[:32]


index = json.loads(CANDIDATES.read_text())
row = index[0]
print("recorded candidate_id:", row["candidate_id"])
print("state_id:", row["state_id"])
print("task:", row["task"], "group:", row["source_group"], "step:", row["decision_step"],
      "slot:", row["slot"])

plan_hashes = {}
for plan in sorted(PLANS.glob("*.json")):
    plan_hashes[plan.name] = hashlib.sha256(plan.read_bytes()).hexdigest()

for name, sha in plan_hashes.items():
    key = candidate_key(sha, row["task"], row["source_group"], row["decision_step"], row["slot"],
                        seed_for(20261116, row["source_group"], row["decision_step"], row["slot"]))
    state = "state_" + digest([sha, row["task"], row["source_group"], row["decision_step"]])[:32]
    hit = " <== MATCH" if key == row["candidate_id"] else ""
    hit_state = " (state match)" if state == row["state_id"] else ""
    print(f"{sha[:16]}  {name}{hit}{hit_state}")
