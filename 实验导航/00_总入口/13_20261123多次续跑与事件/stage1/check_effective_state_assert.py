"""Does (a) count effective states, and does the gate notice when there are too few?

The defect this guards against: eligibility compared len(kept) -- every state with a complete
grid -- against the floor of ten, while section 5.3 defines 有效状态数 as the states with
MS_c - MS_r > 0.  On the real tree that is 30 versus 2 to 7, so three events entered the Holm
family that the protocol excludes.  Both patches compiled; only running the chain and seeing
holm_order change revealed it.

So two things are tested:
  1. effective_states counts by the section 5.3 definition, on synthetic designs with known
     answers, including one where the grid count passes but the effective count fails;
  2. eligibility actually uses that count, not the grid count.
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path("/srv/wam/data/WAMFailureRoutes/headroom_event_chain_20261123/stage1")
sys.path.insert(0, str(HERE))
import gate as G  # noqa: E402


def design_with(effective_flags):
    """One column-set per state.  effective_flags[i] says whether state i carries variance.

    A state contributes candidate variance when its candidates differ in mean.  So an
    'effective' state gets candidates whose column means separate; an 'ineffective' one gets
    identical rows, which makes MS_c = 0 and MS_r = 0.
    """
    columns = {name: {} for name in ("success", "E_contact", "E_lift", "E_hold", "E_drop")}
    meta = {}
    for i, eff in enumerate(effective_flags):
        sid = f"s{i:02d}"
        meta[sid] = {"n_candidates": 4, "k": 3, "source_group": "g", "decision_step": 0,
                     "partition": "fit", "task": "t"}
        for c in range(4):
            for j in range(1, 7):
                if eff:
                    # candidate 0 always succeeds, others never: large MS_c
                    v = 1.0 if c == 0 else 0.0
                else:
                    # EVERY candidate identical.  Making three succeed and one fail would
                    # still separate the candidate means, so MS_c > 0 and the state counts as
                    # effective -- that is what my first version did, and it is why every
                    # state came back effective.
                    v = 1.0
                columns["success"][(sid, c, j)] = v
                columns["E_lift"][(sid, c, j)] = v
                columns["E_contact"][(sid, c, j)] = 1.0
                columns["E_hold"][(sid, c, j)] = 40.0 + (c if eff else 0)
                columns["E_drop"][(sid, c, j)] = 0.0
    return {"columns": columns, "meta": meta, "columns_N": 6,
            "layers": {s: "M" for s in meta}, "protocol_order": {"M": list(meta)},
            "r0": {}, "start": {}}


def main():
    ok = True
    cases = [
        ("all 12 effective", [True] * 12, 12),
        ("none effective", [False] * 12, 0),
        ("6 of 12 effective", [True] * 6 + [False] * 6, 6),
    ]
    print("effective_states counts by the section 5.3 definition:")
    for name, flags, expected in cases:
        design = design_with(flags)
        states = list(design["meta"])
        got = G.effective_states(design, "M", "success", states)
        good = got == expected
        print(f"  {name:22s} expected {expected:2d}  got {got:2d}  {'ok' if good else 'FAIL'}")
        ok = ok and good

    print()
    print("eligibility uses the effective count, not the grid count:")
    # twelve states with grids, only three effective: grid count passes, effective fails
    design = design_with([True] * 3 + [False] * 9)
    states = list(design["meta"])
    eff = G.effective_states(design, "M", "success", states)
    print(f"  grids = {len(states)}, effective = {eff}, floor = 10")
    kept = states
    included_eff, count_eff, _ = G.eligibility("E_lift", kept, 0.5, None, effective=eff)
    included_grid, count_grid, _ = G.eligibility("E_lift", kept, 0.5, None)
    print(f"  with effective count: included={included_eff} (must be False)")
    print(f"  with grid count only: included={included_grid} (must be True -- this is the bug)")
    if included_eff is not False:
        print("  FAIL: eligibility ignored the effective count")
        ok = False
    if included_grid is not True:
        print("  FAIL: the grid-count fallback no longer reproduces the old behaviour")
        ok = False

    print()
    print("the two paths disagree exactly where they should:", ok)
    out = {"pass": ok, "effective": eff, "grids": len(states)}
    (HERE / "effective_state_assert.json").write_text(
        json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
