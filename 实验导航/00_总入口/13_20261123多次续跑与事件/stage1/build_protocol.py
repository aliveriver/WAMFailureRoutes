"""Build stage1/protocol.json: frozen stratified sampling order.

Order rules (goal section 5.1):
  * layers from r=0 labels only: M (0<k<4, N=30), F (k=0, N=31), S (k=4, N=501)
  * within a layer, sort by SHA256("stage1-sample", state_id)
  * S first rotates over tasks (each round takes, per task, the hash-smallest
    not-yet-selected state), then falls back to hash order
  * selection always takes a prefix, so shrinking is truncation only

Run from the repo root: python outputs/headroom_event_chain_20261123/stage1/build_protocol.py
"""
import hashlib
import json
from collections import defaultdict
from pathlib import Path

OUT_DIR = Path(__file__).resolve().parent
CANDIDATES = Path("outputs/libero_spatial_action_consequence_20261116/revision_20261118/"
                  "delivery_20261119/final_audit/candidates.json")
SALT = "stage1-sample"


def h(state_id):
    return hashlib.sha256(f"{SALT}\u0000{state_id}".encode()).hexdigest()


def main():
    rows = json.loads(CANDIDATES.read_text(encoding="utf-8"))
    by_state = defaultdict(list)
    for row in rows:
        by_state[row["state_id"]].append(row)

    layers = {"M": [], "F": [], "S": []}
    for state_id, state_rows in by_state.items():
        k = sum(1 for r in state_rows if r["success"])
        layer = "F" if k == 0 else ("S" if k == len(state_rows) else "M")
        layers[layer].append({"state_id": state_id, "task": state_rows[0]["task"],
                              "partition": state_rows[0]["partition"],
                              "source_group": state_rows[0]["source_group"],
                              "decision_step": state_rows[0]["decision_step"], "k": k,
                              "hash": h(state_id)})

    for layer in ("M", "F"):
        layers[layer].sort(key=lambda item: item["hash"])

    # S: task rotation first, then hash
    remaining = defaultdict(list)
    for item in layers["S"]:
        remaining[item["task"]].append(item)
    for task in remaining:
        remaining[task].sort(key=lambda item: item["hash"])
    ordered, cursor = [], {task: 0 for task in remaining}
    tasks = sorted(remaining)
    while any(cursor[t] < len(remaining[t]) for t in tasks):
        for task in tasks:
            if cursor[task] < len(remaining[task]):
                ordered.append(remaining[task][cursor[task]])
                cursor[task] += 1
    layers["S"] = ordered

    sizes = {"M": len(layers["M"]), "F": len(layers["F"]), "S": len(layers["S"])}
    protocol = {
        "stage": "stage1",
        "frozen_at": "2026-11-23",
        "salt": SALT,
        "hash_rule": "hex sha256 of (salt + NUL + state_id)",
        "layer_sizes": sizes,
        "layer_definition": {"M": "0 < k < 4", "F": "k = 0", "S": "k = 4"},
        "default_sample": {"n_M": 30, "n_F": 8, "n_S": 32, "K": 8},
        "weights": "overall = sum_h (N_h/562) * (equal-weight mean inside layer h)",
        "order": {layer: [item["state_id"] for item in layers[layer]] for layer in ("M", "F", "S")},
        "details": {layer: layers[layer] for layer in ("M", "F", "S")},
        "seed_rule": {
            "r0": "int(digest([20261116, source_group, [decision_step, absolute_step]])[:8], 16)",
            "new": "int(digest([20261116, source_group, [decision_step, absolute_step, 'rep', r]])[:8], 16)",
            "note": "candidate slot never enters the seed; the four candidates of a state share a column",
        },
        "extra_seed_salt": "20261116",
        "estimator_pointer": "stage0/estimands.md (sha256 b104f8408d885ce3d6e6f78316d4d17f9839c6b10b66ed348c9b5e5c6d6a3bc6)",
    }
    (OUT_DIR / "protocol.json").write_text(json.dumps(protocol, indent=1, ensure_ascii=False) + "\n",
                                           encoding="utf-8")
    print("layer sizes", sizes)
    print("M prefix (first 8):", protocol["order"]["M"][:8])
    print("F prefix (first 8):", protocol["order"]["F"][:8])
    print("S prefix (first 8):", protocol["order"]["S"][:8])
    print("S prefix tasks:", [item["task"][:28] for item in layers["S"][:8]])
    print("M decision steps:", [item["decision_step"] for item in layers["M"]])
    print("M partitions:", [item["partition"] for item in layers["M"]])


if __name__ == "__main__":
    main()
