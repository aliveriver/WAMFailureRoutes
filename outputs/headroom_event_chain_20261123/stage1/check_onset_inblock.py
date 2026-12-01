"""Is onset_step really 1-based, and does in_block cut at exactly 16?

Section 5.2 defines onset_step as the first relative step where the condition holds,
counted from 1 -- 'the state after the first executed action is step 1'.  in_block is
1[onset_step <= 16], because the block is 16 actions.

An off-by-one here silently moves the block boundary: onset_step=17 would be called
in-block if the cut were <=17, and a genuinely block-internal event reported at 1
instead of 0 would look later than it is.  §9 check 4 asks for exactly this.

This re-derives both from raw runs whose block boundaries are known, and cross-checks
against the stored in_block columns in events_r0.csv.
"""
import csv
import json
import sys
from pathlib import Path

import h5py
import numpy as np

HERE = Path("/home/Data3/duankaidi/WAMFailureRoutes/headroom_event_chain_20261123/stage1")
EVENTS_DIR = HERE.parent / "stage0" / "events"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(EVENTS_DIR))
import events as E  # noqa: E402


def first_onset(mask):
    """1-based index of the first True, or None.  Matches events.onset's convention."""
    hits = np.flatnonzero(mask)
    return None if not len(hits) else int(hits[0]) + 1


def main():
    heights = json.loads((EVENTS_DIR / "initial_heights.json").read_text())
    heights = heights.get("heights", heights)
    thresholds = E.Thresholds()

    runs = sorted((HERE / "runs").glob("*/r*/*_rep*.hdf5"))[:60]
    checked = 0
    onset_mismatch = []
    cut_mismatch = []
    onset_values = []

    for path in runs:
        with h5py.File(path, "r") as handle:
            meta = json.loads(handle.attrs["metadata"])
        z0 = heights.get(meta["source_group"])
        if z0 is None:
            continue
        trace = E.load_trace(path)
        result = E.compute(trace, z0, thresholds)

        both = trace.contacts[:, 0] & trace.contacts[:, 1]
        lifted = trace.pose_z >= z0 + thresholds.lift_cm / 100.0
        for key, mask in (("E_contact", both), ("E_lift", lifted)):
            # events.compute reports the onset of the LONGEST qualifying run, not the
            # first frame that satisfies the mask -- onset() is called with best_contact
            # / best_lift.  Re-derive the same thing so the comparison is meaningful.
            runs = E.runs(mask)
            longest = max((length for _, length in runs), default=0)
            best = max(runs, key=lambda item: item[1], default=None)
            mine = None if best is None else int(best[0])
            theirs = result.get(key + "_onset")
            if mine is not None and theirs is not None and int(theirs) != int(mine):
                onset_mismatch.append({"file": path.name, "event": key,
                                       "mine": mine, "theirs": int(theirs)})
            if mine is not None:
                onset_values.append(mine)

        # in_block must be 1 exactly when that same onset <= 16
        for key in ("E_contact", "E_lift"):
            onset_v = result.get(key + "_onset")
            block_key = "in_block_" + key
            if block_key in result:
                expected = 0 if onset_v is None else int(onset_v <= 16)
                if int(result[block_key]) != expected:
                    cut_mismatch.append({"file": path.name, "event": key,
                                         "onset": onset_v, "in_block": result[block_key],
                                         "expected": expected})
        checked += 1

    print(f"runs checked: {checked}")
    print(f"onset disagreements between events.compute and a direct 1-based re-derivation: "
          f"{len(onset_mismatch)}")
    for row in onset_mismatch[:3]:
        print("   ", row)
    print(f"in_block cut disagreements (onset<=16): {len(cut_mismatch)}")
    for row in cut_mismatch[:3]:
        print("   ", row)

    if onset_values:
        arr = np.asarray(onset_values)
        print()
        print(f"onset range: {arr.min()} .. {arr.max()}   (1-based, so min must be >= 1)")
        print(f"onsets equal to 0 (would prove 0-based): {int((arr == 0).sum())}")

    # and the stored csv must agree with the same cut
    csv_rows = list(csv.DictReader((EVENTS_DIR / "events_r0.csv").open(encoding="utf-8")))
    csv_bad = 0
    for row in csv_rows:
        for key in ("E_contact", "E_lift"):
            raw = row.get(key + "_onset")
            if raw in (None, "", "None"):
                expected = 0
            else:
                expected = int(float(raw) <= 16)
            stored = row.get("in_block_" + key)
            if stored not in (None, "", "None") and int(float(stored)) != expected:
                csv_bad += 1
    print()
    print(f"events_r0.csv rows where in_block disagrees with onset<=16: {csv_bad} of {len(csv_rows)}")

    ok = not onset_mismatch and not cut_mismatch and csv_bad == 0
    out = {"runs_checked": checked,
           "onset_mismatch": len(onset_mismatch),
           "in_block_mismatch": len(cut_mismatch),
           "csv_in_block_mismatch": csv_bad,
           "onset_min": int(np.min(onset_values)) if onset_values else None,
           "pass": bool(ok)}
    (HERE / "onset_inblock_check.json").write_text(
        json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print()
    print("onset/in_block conventions correct:", ok)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
