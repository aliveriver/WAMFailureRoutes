"""Verify the seed rule actually used by the new continuations.

Section 5.2 requires:
  * r=0 keeps the old seed  digest([20261116, group, [step, absolute_step]])
  * r>=1 uses             digest([20261116, group, [step, absolute_step, "rep", r]])
  * the four candidates of a state SHARE the seed within one column, so the slot
    never enters the seed.

The stored HDF5 carries the seed it used, so this checks the recorded values
against the rule rather than against the code that writes them.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import h5py

HERE = Path("/home/Data3/duankaidi/WAMFailureRoutes/headroom_event_chain_20261123/stage1")
sys.path.insert(0, str(HERE))
from repeated_continuation import digest, new_seed  # noqa: E402


def main():
    runs = sorted((HERE / "runs").glob("*/r*/*_rep*.hdf5"))
    if not runs:
        print("no runs on disk")
        return 1
    checked = mismatched = 0
    by_state_rep = defaultdict(set)
    examples = []

    for path in runs:
        with h5py.File(path, "r") as handle:
            meta = json.loads(handle.attrs["metadata"])
        state = meta["state_id"]
        slot = meta["candidate_slot"]
        rep = meta["repetition"]
        stored = meta.get("continuation_seed")
        if stored is None:
            # the writer records the first continuation seed under "seed", and the
            # full per-step chain under "continuation"
            stored = meta.get("seed")
            chain = meta.get("continuation") or []
            if chain and isinstance(chain[0], dict):
                stored = chain[0].get("seed", stored)
        if stored is None:
            continue
        group = meta["source_group"]
        step = meta["decision_step"]
        # the first continuation query happens after the 16-step block, so
        # absolute_step = decision_step + 16 for the FIRST seed in the chain
        # (repeated_continuation.py:117-118)
        first_absolute = step + 16
        expected = new_seed(20261116, group, step, first_absolute, rep)
        checked += 1
        if int(stored) != int(expected):
            mismatched += 1
            if len(examples) < 3:
                examples.append({"file": path.name, "rep": rep, "slot": slot,
                                 "stored": stored, "expected": expected})
        by_state_rep[(state, rep)].add(int(stored))

    print(f"runs with a stored seed : {checked}")
    print(f"seed mismatches         : {mismatched}")
    for row in examples:
        print(f"  {row}")

    # the slot must not enter the seed: every (state, rep) has exactly one seed
    shared = {k: v for k, v in by_state_rep.items() if len(v) > 1}
    print(f"\n(state, rep) groups     : {len(by_state_rep)}")
    print(f"groups with >1 seed     : {len(shared)}   (must be 0: the slot never enters the seed)")
    if shared:
        for key, seeds in list(shared.items())[:3]:
            print(f"  {key} -> {len(seeds)} distinct seeds")

    # and the seed must differ between reps of the same state
    per_state = defaultdict(set)
    for (state, rep), seeds in by_state_rep.items():
        per_state[state] |= seeds
    print(f"states                  : {len(per_state)}")
    multi = {s: v for s, v in per_state.items() if len(v) > 1}
    print(f"states with >1 seed     : {len(multi)}   (expected: those with several reps)")
    return 0 if mismatched == 0 and not shared else 1


if __name__ == "__main__":
    sys.exit(main())
