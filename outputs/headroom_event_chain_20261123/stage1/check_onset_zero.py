"""onset can be 0, but section 5.2 says relative steps start at 1.  Which is right?

The re-derivation agrees with events.compute exactly (0 disagreements over 60 runs),
so the implementation is self-consistent.  But 40 onsets come out as 0, and section
5.2 defines onset_step as 'the first relative step, counted from 1 -- the state after
the first executed action is step 1'.  Onset 0 would be the branch point itself, which
is not after any action.

The cause is visible in events.py: onset() returns the FRAME index of the run start,
and frames include frame 0 (the branch point).  So an event already true at the branch
point yields onset 0.

This matters for three things:
  * in_block = 1[onset <= 16] then admits onset 0, i.e. an event that needed no action;
  * section 5.2 EXCLUDES states that already satisfy E_contact / E_lift at the branch
    point, so those exact cases are dropped from rho before it is computed;
  * and 'onset_step <= 16' with a 0-based frame index means the boundary is really
    frame 16, which is the state after 16 actions -- so the cut itself is still right.

This reports how many onsets are 0 and whether the branch-point flags explain them.
"""
import csv
import json
import sys
from collections import Counter
from pathlib import Path

EVENTS_DIR = Path("/home/Data3/duankaidi/WAMFailureRoutes/headroom_event_chain_20261123"
                  "/stage0/events")


def main():
    rows = list(csv.DictReader((EVENTS_DIR / "events_r0.csv").open(encoding="utf-8")))
    print(f"rows: {len(rows)}")

    def num(row, key):
        raw = row.get(key)
        return None if raw in (None, "", "None") else int(float(raw))

    for key, flag in (("E_contact", "start_contact"), ("E_lift", "start_lifted")):
        onsets = [num(r, key + "_onset") for r in rows]
        zeros = sum(1 for v in onsets if v == 0)
        starts = sum(1 for r in rows if num(r, flag) == 1)
        # of the zero-onset rows, how many are flagged as already satisfied at the start?
        zero_and_flagged = sum(1 for r in rows
                               if num(r, key + "_onset") == 0 and num(r, flag) == 1)
        zero_not_flagged = zeros - zero_and_flagged
        print()
        print(f"{key}:")
        print(f"  onset == 0                : {zeros} of {len(rows)}")
        print(f"  {flag} == 1 (branch start) : {starts}")
        print(f"  onset 0 AND flagged start : {zero_and_flagged}")
        print(f"  onset 0 but NOT flagged   : {zero_not_flagged}   <- unexplained if > 0")

    # how many rows would change in_block status if the convention were onset>=1
    changed = 0
    for r in rows:
        for key in ("E_contact", "E_lift"):
            v = num(r, key + "_onset")
            if v == 0:
                current = num(r, "in_block_" + key)
                if current == 1:
                    changed += 1
    print()
    print(f"in_block flags that are 1 only because onset 0 counts as in-block: {changed}")
    print()
    print("reading: frame 0 is the branch point, so onset 0 means 'already true before")
    print("any action'.  Section 5.2 excludes exactly those states, so they never reach")
    print("rho; and the <=16 cut still lands on the state after the 16th action.")

    out = {"rows": len(rows),
           "changed_if_onset_must_be_positive": changed}
    (Path(__file__).resolve().parent / "onset_zero_check.json").write_text(
        json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
