"""Do the stored continuation runs follow section 5.2's seed rule?

Section 5.2: a new continuation at repetition r uses
    int(digest([20261116, source_group, [decision_step, absolute_step, "rep", r]])[:8], 16)
with absolute_step = decision_step + 16 for the FIRST continuation query, because the 16-step
block is replayed first and the frozen policy is only queried afterwards.

repeated_continuation.py computes this from decision_step + relative with the block queued,
so the first query lands at relative=16.  That reasoning is easy to get wrong -- I have
gotten the absolute_step rule wrong once already this project -- so this checks it against
what the files actually recorded: for every stored run, recompute the seed from the
metadata and compare with the seed written into the file.
"""
import hashlib
import json
import sys
from pathlib import Path

import h5py

HERE = Path("/home/Data3/duankaidi/WAMFailureRoutes/headroom_event_chain_20261123/stage1")
SEED_BASE = 20261116


def digest(value):
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"),
                         ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def main(limit=200):
    runs = sorted((HERE / "runs").glob("*/r*/*_rep*.hdf5"))
    if not runs:
        print("no runs found")
        return 1
    print(f"runs on disk: {len(runs)}; checking first {min(limit, len(runs))}")

    first_ok = first_bad = 0
    chain_ok = chain_bad = 0
    bad_examples = []
    offsets = {}
    per_rep = {}

    for path in runs[:limit]:
        with h5py.File(path, "r") as handle:
            meta = json.loads(handle.attrs["metadata"])
        group = meta.get("source_group")
        step = meta.get("decision_step")
        rep = meta.get("repetition") or meta.get("repeat")
        cont = meta.get("continuation") or []
        if not cont or group is None or step is None or rep is None:
            continue

        # first continuation query: the block is replayed first, so absolute_step is
        # decision_step + 16 and the recorded entry should say so
        first = cont[0]
        abs_step = first.get("absolute_step")
        offsets[abs_step - step if abs_step is not None else None] = \
            offsets.get(abs_step - step if abs_step is not None else None, 0) + 1
        want = int(digest([SEED_BASE, group, [step, abs_step, "rep", rep]])[:8], 16)
        slot = per_rep.setdefault(rep, {"ok": 0, "bad": 0})
        if want == first.get("seed"):
            first_ok += 1
            slot["ok"] += 1
        else:
            first_bad += 1
            slot["bad"] += 1
            if len(bad_examples) < 3:
                bad_examples.append({"file": path.name, "step": step,
                                     "abs_step": abs_step, "rep": rep,
                                     "recorded": first.get("seed"), "recomputed": want})

        # every later query must satisfy the same rule at its own absolute_step
        for entry in cont:
            a = entry.get("absolute_step")
            w = int(digest([SEED_BASE, group, [step, a, "rep", rep]])[:8], 16)
            if w == entry.get("seed"):
                chain_ok += 1
            else:
                chain_bad += 1

    print()
    print(f"first continuation entry: {first_ok} match, {first_bad} mismatch")
    print(f"all continuation entries: {chain_ok} match, {chain_bad} mismatch")
    print()
    print("per repetition: how many runs matched the rule")
    for rep in sorted(per_rep):
        row = per_rep[rep]
        flag = "" if row["bad"] == 0 else "  <-- MISMATCH"
        print(f"  r={rep}: {row['ok']} ok, {row['bad']} bad{flag}")
    print()
    print("absolute_step - decision_step observed for the FIRST query:")
    for off, count in sorted(offsets.items(), key=lambda kv: (kv[0] is None, kv[0])):
        print(f"  {off}: {count} runs")
    print()
    if 16 in offsets:
        print("16 is the expected offset: the 16-step block is replayed before the frozen")
        print("policy is queried, so the first continuation absolute_step is step + 16.")
    if first_bad or chain_bad:
        print()
        print("MISMATCHES -- the seed rule is not what the files contain:")
        for ex in bad_examples:
            print(f"  {ex}")
    ok = (first_bad == 0 and chain_bad == 0)
    out = {"runs_checked": min(limit, len(runs)), "first_ok": first_ok,
           "first_bad": first_bad, "chain_ok": chain_ok, "chain_bad": chain_bad,
           "first_offset_counts": {str(k): v for k, v in offsets.items()},
           "per_rep": {str(k): v for k, v in sorted(per_rep.items())},
           "pass": ok}
    (HERE / "seed_rule_recheck.json").write_text(
        json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print()
    print("seed rule holds on every checked run:", ok)
    return 0 if ok else 1


if __name__ == "__main__":
    n = 200
    for arg in sys.argv[1:]:
        if arg.startswith("--limit="):
            n = int(arg.split("=", 1)[1])
    sys.exit(main(limit=n))
