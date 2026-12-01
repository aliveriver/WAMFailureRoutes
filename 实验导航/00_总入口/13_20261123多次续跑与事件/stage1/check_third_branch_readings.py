"""Is the third branch refuted only by an event that has no variation at all?

The third branch says: if M-layer rho_success and EVERY tested event rho are below 0.5, the
mixture layer is dominated by a deterministic candidate effect and the paper's denoising premise
does not transfer.  At K=7 it comes out applies=False with rho values 0.493, 0.774, 0.580, 1.000.

Two of those numbers are carrying the verdict: E_lift 0.774 (a real event with real spread) and
E_drop 1.000.  But E_drop's 1.000 comes from the boundary rule -- sigma_c^2 truncated to zero is
recorded as rho=1 -- and E_drop has ZERO effective states.  An event with no candidate variation
cannot testify that candidate effects are strong; its rho=1 says the opposite of what it is being
used to say.  Counting it as "not below 0.5" leans on a number the protocol only defines as a
convention.

So this recomputes the branch under three admissible readings and states which conclusions each
supports:

  A. as implemented -- all four rho values, E_drop's boundary 1.0 counts
  B. excluding boundary-rule rho values (those whose sigma_c^2 was truncated to zero)
  C. excluding events that fail precondition (a), i.e. zero effective states

A and B and C are all defensible readings of "every tested event"; the point is that the report
must say which one it used, because B and C can flip the answer.
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path("/srv/wam/data/WAMFailureRoutes/headroom_event_chain_20261123/stage1")
sys.path.insert(0, str(HERE))
import analysis as A  # noqa: E402
import run_analysis as R  # noqa: E402

MANIFEST = ("/srv/wam/data/WAMFailureRoutes/libero_spatial_action_consequence_20261116"
            "/revision_20261118/delivery_20261119/final_audit/candidates.json")
EVENTS = ("E_contact", "E_lift", "E_hold", "E_drop")


def main():
    protocol = json.loads((HERE / "protocol.json").read_text())
    design, info = R.build(HERE, protocol, MANIFEST,
                           str(HERE.parent / "stage0" / "events" / "initial_heights.json"))
    n_m = json.loads((HERE / "protocol_final.json").read_text())["configuration"]["n_M"]
    states = [s for s in protocol["order"]["M"][:n_m] if s in design["meta"]]
    K = design["columns_N"]
    gate = json.loads((HERE / "dryrun_gate.json").read_text())
    print(f"K={K}, {len(states)} M states")
    print()

    rows = []
    print(f"{'event':11s} {'rho':>7s} {'sigma2_c':>9s} {'effective':>10s} {'truncated':>10s}")
    for lab in EVENTS:
        try:
            comp = A.pooled_components(design, "M", lab, states)
        except Exception as exc:
            print(f"{lab:11s} error {exc}")
            continue
        rho = comp.get("rho")
        sc = comp.get("sigma2_c")
        truncated = bool(sc is not None and sc <= 0)
        # effective_states is defined in gate.py, not analysis.py, and pooled_components does not
        # return it.  My first version looked for it on analysis and silently got None, which made
        # reading C exclude every event and print 'cannot be evaluated' -- a script bug that read
        # like a data fact.  Import it from the module that actually has it.
        eff = comp.get("effective_states")
        if eff is None:
            try:
                import gate as G
                eff = G.effective_states(design, "M", lab, states)
            except Exception:
                eff = None
        print(f"{lab:11s} {('%.4f' % rho) if rho is not None else '-':>7s} "
              f"{('%.5f' % sc) if sc is not None else '-':>9s} "
              f"{str(eff):>10s} {str(truncated):>10s}")
        rows.append({"label": lab, "rho": rho, "sigma2_c": sc,
                     "truncated": truncated, "effective_states": eff})

    success = A.pooled_components(design, "M", "success", states)
    rho_s = success.get("rho")
    print()
    print(f"rho_success = {rho_s:.4f}")
    print()

    def verdict(subset, name):
        if not subset:
            print(f"{name}: no event admissible, branch cannot be evaluated")
            return None
        vals = [r["rho"] for r in subset]
        any_above = any(v is not None and v >= 0.5 for v in vals)
        applies = bool(rho_s is not None and rho_s < 0.5 and not any_above)
        print(f"{name}:")
        print(f"  events admissible: {[r['label'] for r in subset]}")
        print(f"  their rho: {['%.4f' % v for v in vals if v is not None]}")
        print(f"  applies = {applies}" + ("" if applies else
              f"  (refuted by {[r['label'] for r in subset if r['rho'] is not None and r['rho'] >= 0.5]}"))
        return applies

    print("three admissible readings of 'every tested event':")
    print()
    a = verdict([r for r in rows if r["rho"] is not None], "A. as implemented (all events)")
    b = verdict([r for r in rows if r["rho"] is not None and not r["truncated"]],
                "B. excluding boundary-rule rho (sigma_c^2 truncated to 0)")
    c = verdict([r for r in rows if r["rho"] is not None
                 and not r["truncated"]
                 and (r["effective_states"] or 0) > 0],
                "C. excluding events with zero effective states")
    print()
    if a == b == c:
        print("All three readings agree, so the verdict does not depend on the convention.")
    else:
        print("THE READINGS DISAGREE.  The report must state which one it used, and must not")
        print("present a single applies=True/False as though no choice were involved.")

    (HERE / "third_branch_readings.json").write_text(
        json.dumps({"K": K, "rho_success": rho_s, "rows": rows,
                    "A_all": a, "B_no_boundary": b, "C_no_zero_effective": c},
                   indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
