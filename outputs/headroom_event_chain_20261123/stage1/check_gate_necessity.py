"""Does the gate verify the structural premise its own reason ladder depends on?

Section 1 pre-registers e_c >= p_c for E_contact and E_lift -- success physically requires
contact and lift, so a candidate's event rate cannot be below its success rate.  Rung 4 of
the reason ladder then says a necessary-condition event cannot beat success by construction
when q's upper bound is small AND the "event absent but successful" count is zero.

gate.py never evaluates e_c >= p_c.  It reports the absent-but-successful count and q, which
is what rung 4 needs, but nothing checks that the necessity premise actually holds on the
data.  If it failed, rung 4's reasoning would be empty while still printing its conclusion.

This checks the premise per candidate on the current tree, so the ladder's correctness is
verified rather than assumed.
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path("/home/Data3/duankaidi/WAMFailureRoutes/headroom_event_chain_20261123/stage1")
sys.path.insert(0, str(HERE))
import analysis as A  # noqa: E402
import run_analysis as R  # noqa: E402

MANIFEST = ("/home/Data3/duankaidi/WAMFailureRoutes/libero_spatial_action_consequence_20261116"
            "/revision_20261118/delivery_20261119/final_audit/candidates.json")


def main():
    protocol = json.loads((HERE / "protocol.json").read_text())
    design, _ = R.build(HERE, protocol, MANIFEST,
                        str(HERE.parent / "stage0" / "events" / "initial_heights.json"))
    final = json.loads((HERE / "protocol_final.json").read_text())["configuration"]
    n_h = {"M": final["n_M"], "F": final["n_F"], "S": final["n_S"]}

    print(f"{'layer':6s} {'event':11s} {'cands':>6s} {'violations':>11s} {'worst gap':>10s}")
    out = {}
    for layer in ("M", "F", "S"):
        states = [s for s in protocol["order"][layer][:n_h[layer]] if s in design["meta"]]
        for label in ("E_contact", "E_lift"):
            table = design["columns"][label]
            succ = design["columns"]["success"]
            cands = violations = 0
            worst = 0.0
            details = []
            for s in states:
                sm = A.state_matrix(design, layer, "success", s)
                if sm is None:
                    continue
                em = A.state_matrix(design, layer, label, s)
                if em is None:
                    continue
                for c in range(sm.shape[0]):
                    p_c = float(np.mean(sm[c]))
                    e_c = float(np.mean(em[c]))
                    cands += 1
                    gap = p_c - e_c
                    if gap > 1e-12:
                        violations += 1
                        worst = max(worst, gap)
                        if len(details) < 3:
                            details.append({"state": s[:20], "cand": c,
                                            "p_c": round(p_c, 4), "e_c": round(e_c, 4)})
            print(f"{layer:6s} {label:11s} {cands:6d} {violations:11d} {worst:10.4f}")
            for d in details:
                print(f"        {d}")
            out[f"{layer}/{label}"] = {"candidates": cands, "violations": violations,
                                       "worst_gap": worst, "examples": details}

    print()
    total_v = sum(v["violations"] for v in out.values())
    print(f"total necessity violations across all layers and both events: {total_v}")
    if total_v == 0:
        print()
        print("The premise holds everywhere on this data, so rung 4's construction argument")
        print("is sound wherever it fires.  Note this is the same conclusion check_necessity_m")
        print("reached for the M layer earlier; this extends it to F and S as well.")
    else:
        print()
        print("The premise FAILS somewhere.  Rung 4 must not be used for those layers or")
        print("events: its argument depends on necessity holding, and here it does not.")
    out["total_violations"] = total_v
    (HERE / "gate_necessity_check.json").write_text(
        json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
