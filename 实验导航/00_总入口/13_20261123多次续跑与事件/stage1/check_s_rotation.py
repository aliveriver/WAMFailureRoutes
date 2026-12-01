"""Does the S-layer order actually follow section 5.1's task-rotation rule?

Section 5.1: 'S layer first rotates by task (each round taking the hash-smallest unselected
state of every task), then by hash.'

That is a specific procedure with a specific consequence: consecutive positions in the order
must cycle through all ten tasks before any task contributes a second state, and within each
round the states must be ordered by hash.  If the implementation instead sorted everything by
hash, the first n_S states would be dominated by whichever tasks happen to have small hashes --
and every downstream stage that truncates the S prefix would inherit a biased sample.

The protocol stores the order but not the rule, so this recomputes the expected order from the
candidates file and compares.
"""
import hashlib
import json
from collections import defaultdict
from pathlib import Path

HERE = Path("/srv/wam/data/WAMFailureRoutes/headroom_event_chain_20261123/stage1")
MANIFEST = ("/srv/wam/data/WAMFailureRoutes/libero_spatial_action_consequence_20261116"
            "/revision_20261118/delivery_20261119/final_audit/candidates.json")
SALT = "stage1-sample"


def digest_state(state_id):
    # The protocol states the rule outright: 'hex sha256 of (salt + NUL + state_id)'.
    # I guessed a JSON encoding twice and matched nothing both times; reading the recorded
    # rule instead of inferring it is what makes this check mean anything.
    payload = (SALT + chr(0) + state_id).encode()
    return hashlib.sha256(payload).hexdigest()


def main():
    proto = json.loads((HERE / "protocol.json").read_text())
    order_s = proto["order"]["S"]
    salt = proto.get("salt")
    print(f"protocol salt: {salt!r}  (this script assumes {SALT!r})")

    cands = json.loads(Path(MANIFEST).read_text())
    rows = cands["candidates"] if isinstance(cands, dict) and "candidates" in cands else cands
    by_state = {}
    for c in rows:
        sid = c["state_id"]
        rec = by_state.setdefault(sid, {"task": c["task"], "k": 0})
        rec["k"] += int(bool(c["success"]))
    print(f"states in manifest: {len(by_state)}")

    s_states = [s for s, r in by_state.items() if r["k"] == 4]
    print(f"all-success states (S layer): {len(s_states)}")
    if len(s_states) != len(order_s):
        print(f"  NOTE: protocol S has {len(order_s)}, manifest gives {len(s_states)}")

    # rebuild the rotation: round r takes, for each task in order, that task's r-th smallest hash
    by_task = defaultdict(list)
    for s in s_states:
        by_task[by_state[s]["task"]].append((digest_state(s), s))
    for t in by_task:
        by_task[t].sort()
    tasks = sorted(by_task)
    expected = []
    depth = 0
    while any(len(by_task[t]) > depth for t in tasks):
        for t in tasks:
            if len(by_task[t]) > depth:
                expected.append(by_task[t][depth][1])
        depth += 1

    same = expected == order_s
    print()
    print(f"rebuilt rotation matches the protocol order exactly: {same}")
    if not same:
        mism = next((i for i, (a, b) in enumerate(zip(expected, order_s)) if a != b), None)
        print(f"  first mismatch at position {mism}")
        if mism is not None:
            print(f"    expected {expected[mism]}")
            print(f"    protocol {order_s[mism]}")

    # what a plain hash sort would give, to show the rule matters
    hash_only = [s for _, s in sorted((digest_state(s), s) for s in s_states)]
    same_hash = hash_only == order_s
    print(f"a plain hash sort would match: {same_hash}")
    print()
    print("task composition of the first 32 positions under each rule:")
    for name, seq in (("rotation", expected), ("hash sort", hash_only)):
        seen = defaultdict(int)
        for s in seq[:32]:
            seen[by_state[s]["task"]] += 1
        print(f"  {name:10s}: {len(seen)} distinct tasks in 32 positions")
    print()
    if same and not same_hash:
        print("The protocol implements the rotation, and the two rules genuinely differ -- so")
        print("the S prefix is a balanced sample rather than a hash accident.")
    elif same and same_hash:
        print("Both rules agree here, so this data cannot distinguish them; the check proves")
        print("the order is hash-consistent but not that rotation was implemented.")
    else:
        print("The protocol order does NOT match the rotation.  Every stage that truncates the")
        print("S prefix inherits whatever bias that produced.")

    # M and F are pure hash order (no rotation), so verify them too -- a check that only
    # covers the layer with the complicated rule would miss a plain ordering bug elsewhere.
    print()
    print("M and F layers (hash order, no rotation):")
    for layer, k_want in (("M", None), ("F", 0)):
        seq = proto["order"][layer]
        if k_want is None:
            pool = [s for s, r in by_state.items() if 0 < r["k"] < 4]
        else:
            pool = [s for s, r in by_state.items() if r["k"] == k_want]
        rebuilt = [s for _, s in sorted((digest_state(s), s) for s in pool)]
        print(f"  {layer}: protocol {len(seq)}, rebuilt {len(rebuilt)}, match {rebuilt == seq}")

    # and confirm the protocol's recorded task matches the manifest, so the ordering above is
    # not built on one file's labels while the protocol used another's
    print()
    det = proto.get("details") or {}
    mismatched = 0
    for layer in ("M", "F", "S"):
        for entry in det.get(layer) or []:
            sid = entry.get("state_id")
            if sid in by_state and entry.get("task") != by_state[sid]["task"]:
                mismatched += 1
    print(f"task labels disagreeing between protocol details and manifest: {mismatched}")

    out = {"rotation_matches": same, "hash_sort_matches": same_hash,
           "task_label_mismatches": mismatched,
           "s_states": len(s_states), "protocol_len": len(order_s)}
    (HERE / "s_rotation_check.json").write_text(
        json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
