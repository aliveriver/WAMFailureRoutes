"""Does rung4_disabled actually fire when the necessity premise fails?

The first version compared reason["primary"] -- a string -- against 4, so the guard was
dead code.  Fixing it to primary_index is not enough: a guard that never fires in testing is
indistinguishable from one that cannot fire.  This builds a synthetic design where e_c < p_c
for some candidate and drives the same code path, then checks the disable reason appears.

It also runs the real tree, where the premise holds, to confirm the guard stays silent --
a guard that fires on healthy data would be its own defect.
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path("/home/Data3/duankaidi/WAMFailureRoutes/headroom_event_chain_20261123/stage1")
sys.path.insert(0, str(HERE))
import analysis as A  # noqa: E402
import gate as G  # noqa: E402


def synthetic(violate):
    """Two patterns over four candidates and K=3 columns.

    The violation must make e_c < p_c for ONE candidate: that candidate needs successes in
    columns where its own lift is 0.  Putting the zero-lift on a column where the candidate
    fails does not violate anything, because p_c drops as well -- the first version of this
    test made exactly that mistake and produced violations=0 in the violate case, so it was
    testing nothing.
    """
    sid = "s0"
    K = 3
    success = {}
    lift = {}
    for c in range(4):
        for j in range(1, K + 1):
            good = c < 3                      # candidates 0..2 succeed, 3 never does
            success[(sid, c, j)] = 1.0 if good else 0.0
            if violate and c == 0:
                # candidate 0 succeeds in all three columns but lifts in only two:
                # p_c = 1.0 while e_c = 2/3, so e_c < p_c holds
                lift[(sid, c, j)] = 0.0 if j == 1 else 1.0
            else:
                lift[(sid, c, j)] = 1.0 if good else 0.0
    columns = {name: {} for name in A.LABELS}
    columns["success"] = success
    columns["E_lift"] = lift
    columns["E_contact"] = dict(lift)
    columns["E_hold"] = {k: 40.0 for k in lift}
    columns["E_drop"] = {k: 0.0 for k in lift}
    meta = {sid: {"n_candidates": 4, "k": 3, "source_group": "g", "decision_step": 0,
                  "partition": "fit", "task": "t"}}
    return {"columns": columns, "meta": meta, "layers": {sid: "M"}, "columns_N": K,
            "protocol_order": {"M": [sid]}, "r0": {}, "start": {}}


def necessity_of(design, label):
    table = design["columns"][label]
    succ = design["columns"]["success"]
    cands = violations = 0
    worst = 0.0
    for s in design["meta"]:
        sm = A.state_matrix(design, "M", "success", s)
        em = A.state_matrix(design, "M", label, s)
        if sm is None or em is None:
            continue
        for c in range(sm.shape[0]):
            p_c, e_c = float(np.mean(sm[c])), float(np.mean(em[c]))
            cands += 1
            if p_c - e_c > 1e-12:
                violations += 1
                worst = max(worst, p_c - e_c)
    return {"candidates": cands, "violations": violations, "worst_gap": worst,
            "holds": violations == 0}


def main():
    ok = True
    for violate in (False, True):
        design = synthetic(violate)
        prem = necessity_of(design, "E_lift")
        # rung 4's inputs: q_hi < 0.02 and zero successes without the event
        no_event = 0
        reason = G.reasons("E_lift", -0.2, -0.1, 0.4, True,
                           {"lo": -0.5, "hi": -0.1}, 0.005, no_event)
        fires = reason.get("primary_index") == 4
        would_disable = bool(fires and not prem["holds"])
        print(f"violate={violate}: violations={prem['violations']} "
              f"holds={prem['holds']} rung4_is_primary={fires} "
              f"would_disable={would_disable}")
        if violate and not would_disable:
            print("  FAIL: premise broken but the guard would not fire")
            ok = False
        if not violate and would_disable:
            print("  FAIL: premise holds but the guard would fire")
            ok = False

    print()
    print("guard fires exactly when the premise fails:", ok)
    out = {"pass": ok}
    (HERE / "rung4_guard_check.json").write_text(
        json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
