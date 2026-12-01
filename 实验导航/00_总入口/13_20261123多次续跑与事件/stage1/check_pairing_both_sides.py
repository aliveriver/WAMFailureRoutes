"""The pairing check verifies the success side but never produces a delta.

check4 does the important thing: it shows success_rho on the full six states (0.513) differs
from success_rho on the four kept states (0.612), so the code really does recompute on the
surviving subset.  But event_rho and delta_rho both come back null, which means the check
never confirms the SECOND half of the section 5.2 rule -- that the event rho is computed on
that same subset and the difference is taken between two quantities measured on one set.

A check that verifies one side of a pairing rule can pass while the pairing is still broken on
the other side.  This closes that gap: build a synthetic design where a state must be dropped
for starting already lifted, compute the event rho and the paired success rho, and confirm the
delta uses the paired value rather than the full-set value.
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path("/srv/wam/data/WAMFailureRoutes/headroom_event_chain_20261123/stage1")
sys.path.insert(0, str(HERE))
import analysis as A  # noqa: E402


def build():
    """Six M-layer states, K=6.  Two start already lifted and must be excluded for E_lift.

    The excluded states are given a deliberately DIFFERENT success structure from the kept
    ones, so that using the full-set success rho instead of the paired one changes delta by a
    visible amount.  Without that asymmetry the two would nearly coincide and the test could
    not tell them apart.
    """
    columns = {name: {} for name in A.LABELS}
    meta = {}
    start = {}
    for i in range(6):
        sid = f"s{i}"
        dropped = i >= 4                     # last two start lifted -> excluded for E_lift
        meta[sid] = {"n_candidates": 4, "k": 3, "source_group": "g",
                     "decision_step": 0, "partition": "fit", "task": "t"}
        start[sid] = {"start_lifted": dropped, "start_contact": False}
        for c in range(4):
            for j in range(1, 7):
                if dropped:
                    # The excluded states must have a DIFFERENT success structure from the kept
                    # ones, otherwise the full-set rho and the paired rho coincide and the test
                    # cannot tell which one the estimator used.  Here two candidates always
                    # succeed and two alternate, which is a much larger candidate effect than
                    # the kept states show -- so including them visibly moves the pooled value.
                    columns["success"][(sid, c, j)] = 1.0 if (c < 2 or j % 2 == 1) else 0.0
                    columns["E_lift"][(sid, c, j)] = 1.0     # already lifted, event trivially true
                else:
                    # Candidate means must SEPARATE across columns for any variance to exist.
                    # An earlier version made the same three candidates succeed in every
                    # column, so within-column variance was nil, every rho came out 0.0 and the
                    # two paths became indistinguishable -- the test said so rather than
                    # passing quietly, which is why it is worth keeping.
                    ok = c < 3
                    if ok:
                        # good candidates succeed in most columns but not all: column-to-column
                        # variation supplies sigma2_r while the candidate mean stays high
                        columns["success"][(sid, c, j)] = 0.0 if (c == 0 and j <= 2) else 1.0
                        columns["E_lift"][(sid, c, j)] = 0.0 if (c == 0 and j <= 2) else 1.0
                    else:
                        columns["success"][(sid, c, j)] = 0.0
                        columns["E_lift"][(sid, c, j)] = 0.0
                columns["E_contact"][(sid, c, j)] = 1.0
                columns["E_hold"][(sid, c, j)] = 40.0 + (0.0 if c < 3 else 25.0)
                columns["E_drop"][(sid, c, j)] = 0.0
    return {"columns": columns, "meta": meta, "columns_N": 6,
            "layers": {s: "M" for s in meta}, "protocol_order": {"M": list(meta)},
            "r0": {}, "start": start}


def main():
    design = build()
    states = list(design["meta"])
    kept = [s for s in states if not design["start"][s]["start_lifted"]]
    print(f"states {len(states)}, kept after excluding start_lifted {len(kept)}")

    full = A.pooled_components(design, "M", "success", states)
    paired = A.pooled_components(design, "M", "success", kept)
    event = A.pooled_components(design, "M", "E_lift", kept)
    print(f"  success rho, full set : {full['rho']}")
    print(f"  success rho, kept set : {paired['rho']}")
    print(f"  E_lift  rho, kept set : {event['rho']}")
    print()

    ok = True
    if event["rho"] is None:
        print("  FAIL: event rho is null -- the pairing rule's event side is untested")
        ok = False
    if paired["rho"] is None:
        print("  FAIL: paired success rho is null")
        ok = False

    delta_paired = (None if paired["rho"] is None or event["rho"] is None
                    else paired["rho"] - event["rho"])
    delta_full = (None if full["rho"] is None or event["rho"] is None
                  else full["rho"] - event["rho"])
    print(f"  delta with paired success : {delta_paired}")
    print(f"  delta with full   success : {delta_full}")
    if delta_paired is not None and delta_full is not None:
        gap = abs(delta_paired - delta_full)
        print(f"  the two differ by {gap:.4f}")
        if gap < 1e-6:
            print("  FAIL: the design cannot distinguish the two paths, so it proves nothing")
            ok = False
        else:
            print("  so mistaking one for the other would change the verdict's inputs")
    print()

    # and confirm the estimator actually reports the paired value
    got = A.rho_delta(design, "M", "E_lift", kept)
    print(f"  rho_delta reports success_rho = {got.get('success_rho')}")
    uses_paired = got.get("success_rho") is not None and abs(got["success_rho"] - paired["rho"]) < 1e-12
    print(f"  that equals the paired value, not the full-set value: {uses_paired}")
    if not uses_paired:
        print("  FAIL: rho_delta used the full-set success rho")
        ok = False

    print()
    print("pairing rule verified on BOTH sides:", ok)
    out = {"kept": len(kept), "total": len(states),
           "success_full": full["rho"], "success_paired": paired["rho"],
           "event_rho": event["rho"], "delta_paired": delta_paired,
           "delta_full": delta_full, "rho_delta_uses_paired": bool(uses_paired),
           "pass": ok}
    (HERE / "pairing_both_sides_check.json").write_text(
        json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
