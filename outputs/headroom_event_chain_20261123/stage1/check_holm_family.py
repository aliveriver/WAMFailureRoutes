"""Does the Holm family contain only events that passed the inclusion preconditions?

Section 5.7 is explicit: an event that fails (a) effective states >= 10, (b) base rate
inside [0.02, 0.98] (or the L3 variant) or (c) surviving states >= 10 is marked
'insufficient variation, not tested' and does NOT count toward the Holm family.

gate.py builds the family with `if len(kept) >= 10` alone -- the state-count condition --
and never consults the base rate.  E_contact is saturated at 1.0 in the M layer, so it
fails (b), yet it still joins the family and enlarges m.  Holm's alpha_i = 0.05/(m-i+1)
then punishes every real candidate for an event that was never eligible.

This measures the size difference on the current tree and what it does to the thresholds.
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path("/home/Data3/duankaidi/WAMFailureRoutes/headroom_event_chain_20261123/stage1")
sys.path.insert(0, str(HERE))
import analysis as A  # noqa: E402
import gate as G  # noqa: E402
import run_analysis as R  # noqa: E402

MANIFEST = ("/home/Data3/duankaidi/WAMFailureRoutes/libero_spatial_action_consequence_20261116"
            "/revision_20261118/delivery_20261119/final_audit/candidates.json")


def main():
    protocol = json.loads((HERE / "protocol.json").read_text())
    design, _info = R.build(HERE, protocol, MANIFEST,
                            str(HERE.parent / "stage0" / "events" / "initial_heights.json"))
    final = json.loads((HERE / "protocol_final.json").read_text())["configuration"]
    states = protocol["order"]["M"][: final["n_M"]]

    print(f"K used = {design['columns_N']}, M states = {len(states)}")
    print()
    print(f"{'event':11s} {'kept':>5s} {'base':>7s} {'(a)/(c) ok':>11s} {'(b) ok':>7s} "
          f"{'in family now':>14s} {'should be':>10s}")

    now, should = [], []
    rows = {}
    for label in G.EVENTS:
        # same exclusion rule gate.main uses, kept in step with it rather than re-derived
        kept = states
        if label == "E_contact":
            kept = [s for s in states if not R.start_of(design, s, "start_contact")]
        elif label == "E_lift":
            kept = [s for s in states if not R.start_of(design, s, "start_lifted")]
        table = design["columns"][label]
        values = [table[(s, c, j)] for s in kept for c in range(4)
                  for j in range(1, design["columns_N"] + 1) if (s, c, j) in table]
        base = float(np.mean(values)) if values else None

        if label == "E_hold":
            base_ok = base is not None and base >= 0.02
        elif label == "E_drop":
            lift = design["columns"]["E_lift"]
            joint = [table[(s, c, j)] * lift[(s, c, j)] for s in kept for c in range(4)
                     for j in range(1, design["columns_N"] + 1)
                     if (s, c, j) in table and (s, c, j) in lift]
            jm = float(np.mean(joint)) if joint else None
            base_ok = (base is not None and 0.02 <= base <= 0.98
                       and jm is not None and 0.02 <= jm <= 0.98)
        else:
            base_ok = base is not None and 0.02 <= base <= 0.98

        count_ok = len(kept) >= 10
        in_now = count_ok
        in_should = count_ok and base_ok
        if in_now:
            now.append(label)
        if in_should:
            should.append(label)
        rows[label] = {"kept": len(kept), "base": base, "count_ok": count_ok,
                       "base_ok": bool(base_ok), "in_now": in_now, "in_should": in_should}
        b = "None" if base is None else f"{base:.4f}"
        print(f"{label:11s} {len(kept):5d} {b:>7s} {str(count_ok):>11s} "
              f"{str(bool(base_ok)):>7s} {str(in_now):>14s} {str(in_should):>10s}")

    print()
    m_now, m_should = len(now), len(should)
    print(f"family size now: {m_now} {now}")
    print(f"family size per section 5.7: {m_should} {should}")
    print()
    if m_now != m_should:
        print("first Holm threshold alpha_1 = 0.05/m:")
        print(f"  now           0.05/{m_now} = {0.05/m_now:.6f}")
        print(f"  per 5.7       0.05/{m_should} = {0.05/m_should:.6f}"
              if m_should else "  per 5.7       no family at all")
        print()
        print("An event that fails (b) was never eligible, so including it makes every")
        print("real candidate's threshold stricter than pre-registered.  The direction of")
        print("the error is conservative -- it can only hide a pass, never invent one.")
    else:
        print("no difference on this data")

    out = {"rows": rows, "family_now": now, "family_should": should,
           "m_now": m_now, "m_should": m_should,
           "pass": m_now == m_should}
    (HERE / "holm_family_check.json").write_text(
        json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0 if m_now == m_should else 1


if __name__ == "__main__":
    sys.exit(main())
