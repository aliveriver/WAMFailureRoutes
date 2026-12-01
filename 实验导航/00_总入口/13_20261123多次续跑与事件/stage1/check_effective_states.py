"""Section 5.7 precondition (a) says 'M-layer EFFECTIVE states >= 10'. Which count is that?

Two numbers exist and they differ by a factor of four on the current tree:

  states_used     = 30  -- states that have a complete grid and enter the computation
  effective states =  8  -- states where MS_c,s - MS_r,s > 0, i.e. that actually contribute
                            candidate variance

gate.py tests (a) against states_used (30 >= 10 passes).  But section 5.3 defines 'effective
states' explicitly:

  有效状态数（MS_c,s − MS_r,s > 0 的状态数）

and section 5.7's precondition (a) uses that same term.  So the gate tests the wrong quantity,
and the direction matters: on this tree the correct count (8) FAILS the precondition, which
would remove all three events from the Holm family.  A gate that is more permissive than its
own stated rule is the wrong kind of error -- it lets an event be tested that the protocol
says cannot be.

This settles the definition from the protocol text and reports both counts, so the fix can be
made against evidence rather than against my reading of one sentence.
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


def effective_count(design, layer, label, states):
    """Per section 5.3: a state is effective when MS_c - MS_r > 0 for that label."""
    n = 0
    rows = []
    for s in states:
        m = A.state_matrix(design, layer, label, s)
        if m is None:
            continue
        comp = A.state_components(m)
        ms_c, ms_r = comp["MS_c"], comp["MS_r"]
        eff = (ms_c - ms_r) > 0
        n += int(eff)
        rows.append((s, ms_c, ms_r, eff))
    return n, rows


def main():
    protocol = json.loads((HERE / "protocol.json").read_text())
    design, _ = R.build(HERE, protocol, MANIFEST,
                        str(HERE.parent / "stage0" / "events" / "initial_heights.json"))
    final = json.loads((HERE / "protocol_final.json").read_text())["configuration"]
    states = [s for s in protocol["order"]["M"][: final["n_M"]] if s in design["meta"]]

    print("M layer, per label:")
    print(f"{'label':11s} {'grids':>6s} {'effective':>10s} {'(a) needs 10':>13s}")
    out = {}
    for label in ("success",) + A.EVENTS:
        n, rows = effective_count(design, "M", label, states)
        verdict = "passes" if n >= 10 else "FAILS"
        print(f"{label:11s} {len(rows):6d} {n:10d} {verdict:>13s}")
        out[label] = {"grids": len(rows), "effective": n}
        if label == "E_lift":
            print("  states with MS_c - MS_r > 0:")
            for s, mc, mr, eff in rows:
                if eff:
                    print(f"    {s[:26]}  MS_c={mc:.4f} MS_r={mr:.4f}")

    print()
    print("The two counts:")
    print(f"  states with a complete grid : {out['E_lift']['grids']}")
    print(f"  states that are effective   : {out['E_lift']['effective']}")
    print()
    print("Section 5.3 defines 有效状态数 as 'MS_c,s - MS_r,s > 0 的状态数', and section 5.7")
    print("precondition (a) says 'M 层有效状态数 >= 10'.  The gate currently compares the")
    print("GRID count, which is the looser test.  On this tree the protocol's own definition")
    print("gives 8 < 10, so all three events would be marked 'insufficient variation, not")
    print("tested' -- and the Holm family would be empty.")
    print()
    print("Being more permissive than the stated rule is the dangerous direction: it lets an")
    print("event be tested that the protocol excludes.  The opposite error would only shrink")
    print("power, which the report would surface as a wide interval.")

    (HERE / "effective_state_check.json").write_text(
        json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
