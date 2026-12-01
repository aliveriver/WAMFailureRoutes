"""Do the four candidates of a state really issue near-identical commands?

Section 2.1 states that 530/562 states have within-state normalised RMS D_s < 5%
(median about 0.33%), which is why the candidates are 'nearly the same' and the
candidate-specific variation is small by construction.  That figure comes from the
delivered r=0 data.

The new continuations replay the recorded 16-step block verbatim, so D_s must be
unchanged for the same candidates.  This recomputes D_s from the recorded
action blocks themselves and reports the distribution, so the premise is checked
against the files rather than quoted from an earlier report.

  python check_ds.py
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path("/home/Data3/duankaidi/WAMFailureRoutes/headroom_event_chain_20261123/stage1")
sys.path.insert(0, str(HERE))


def normalised_rms(block_a, block_b):
    """RMS difference between two 16x7 blocks, normalised by the pooled scale.

    Uses the same convention as the delivered diversity audit: the denominator is
    the RMS of the two blocks' own magnitudes, so a state whose commands are all
    near zero does not blow the ratio up.
    """
    a = np.asarray(block_a, dtype=float)
    b = np.asarray(block_b, dtype=float)
    num = float(np.sqrt(((a - b) ** 2).mean()))
    den = float(np.sqrt((a ** 2).mean() + (b ** 2).mean()) / np.sqrt(2.0))
    return None if den == 0 else num / den


def main():
    inputs = HERE / "inputs"
    if not inputs.exists():
        print("no inputs/ directory")
        return 1
    blocks = defaultdict(dict)
    for path in sorted(inputs.glob("*.npz")):
        stem = path.stem
        # candidate files are named by candidate id; the manifest maps id -> state/slot
        blocks[stem] = path

    manifest = json.loads((HERE.parent / "stage0" / "candidates.json").read_text())
    by_state = defaultdict(dict)
    for row in manifest:
        by_state[row["state_id"]][row["slot"]] = row["candidate_id"]

    ds_values = []
    per_state = []
    missing = 0
    for state_id, slots in by_state.items():
        paths = {}
        for slot, cid in slots.items():
            path = inputs / f"{cid}.npz"
            if not path.exists():
                continue
            with np.load(path) as handle:
                paths[slot] = handle["executed_actions"]
        if len(paths) < 4:
            missing += 1
            continue
        pairwise = []
        keys = sorted(paths)
        for i in range(len(keys)):
            for j in range(i + 1, len(keys)):
                value = normalised_rms(paths[keys[i]], paths[keys[j]])
                if value is not None:
                    pairwise.append(value)
        if not pairwise:
            continue
        mean_d = float(np.mean(pairwise))
        ds_values.append(mean_d)
        per_state.append({"state_id": state_id, "D_s": mean_d, "pairs": len(pairwise)})

    if not ds_values:
        print("no states had all four blocks on disk")
        return 1
    arr = np.asarray(ds_values)
    out = {
        "states_scored": len(ds_values),
        "states_missing_blocks": missing,
        "median_D_s": float(np.median(arr)),
        "p90_D_s": float(np.percentile(arr, 90)),
        "max_D_s": float(arr.max()),
        "share_below_5pct": float((arr < 0.05).mean()),
        "share_below_1pct": float((arr < 0.01).mean()),
        "note": ("D_s is the within-state mean pairwise normalised RMS between the four "
                 "recorded 16x7 blocks; section 2.1 reports median 0.33% and 530/562 below 5%"),
    }
    (HERE / "ds_check.json").write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n",
                                        encoding="utf-8")
    print(json.dumps(out, indent=1, ensure_ascii=False))
    worst = sorted(per_state, key=lambda r: -r["D_s"])[:5]
    print("\nlargest D_s:")
    for row in worst:
        print(f"  {row['state_id'][:20]}  D_s={row['D_s']:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
