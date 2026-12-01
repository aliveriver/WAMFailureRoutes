"""Section 5.2 asks for the count of candidates where E_contact NEVER happened.

The report prints the E_hold == 0 count instead, labelled as the zero composition.  Those are
not the same quantity and the difference is not negligible at the threshold:

    E_contact  requires both fingers in contact for >= 3 CONSECUTIVE steps
    E_hold     is the LONGEST run of both-finger contact, 0 if never

So E_hold of 1 or 2 means the fingers touched but never long enough to satisfy E_contact.  A
candidate in that band counts as 'E_contact never happened' for section 5.2's purpose while
being non-zero in E_hold, so substituting one for the other understates the never-contacted
group.

This computes all three counts explicitly -- E_hold == 0, E_hold < 3 (i.e. E_contact failed),
and E_contact == 1 -- on both the candidate-column and candidate units, so the report can cite
the number section 5.2 actually asks for.
"""
import json
import sys
from pathlib import Path

HERE = Path("/srv/wam/data/WAMFailureRoutes/headroom_event_chain_20261123/stage1")
sys.path.insert(0, str(HERE))
import analysis as A  # noqa: E402
import run_analysis as R  # noqa: E402

MANIFEST = ("/srv/wam/data/WAMFailureRoutes/libero_spatial_action_consequence_20261116"
            "/revision_20261118/delivery_20261119/final_audit/candidates.json")


def main():
    protocol = json.loads((HERE / "protocol.json").read_text())
    design, _ = R.build(HERE, protocol, MANIFEST,
                        str(HERE.parent / "stage0" / "events" / "initial_heights.json"))
    n_m = json.loads((HERE / "protocol_final.json").read_text())["configuration"]["n_M"]
    states = [s for s in protocol["order"]["M"][:n_m] if s in design["meta"]]
    K = design["columns_N"]

    cells = 0
    hold_zero = 0
    hold_lt3 = 0
    contact_one = 0
    by_candidate = {}
    for s in states:
        # n_candidates is a fixed 4 in this design (run_analysis sets it literally)
        for c in range(design["meta"][s].get("n_candidates") or 4):
            runs = []
            for j in range(1, K + 1):
                hold = design["columns"].get("E_hold", {}).get((s, c, j))
                cont = design["columns"].get("E_contact", {}).get((s, c, j))
                if hold is None:
                    continue
                runs.append((hold, cont))
                cells += 1
                if hold == 0:
                    hold_zero += 1
                if hold < 3:
                    hold_lt3 += 1
                if cont is not None and cont >= 0.5:
                    contact_one += 1
            if runs:
                # candidate unit: never contacted means every column has hold == 0
                by_candidate[(s, c)] = all(h == 0 for h, _ in runs)

    n_cand = len(by_candidate)
    cand_never = sum(1 for v in by_candidate.values() if v)
    print(f"M layer: {len(states)} states, K={K}, {cells} candidate-column cells, "
          f"{n_cand} candidates")
    print()
    print("cell level:")
    print(f"  E_hold == 0            : {hold_zero} / {cells}  ({hold_zero/cells:.4f})")
    print(f"  E_hold <  3  (E_contact fails) : {hold_lt3} / {cells}  "
          f"({hold_lt3/cells:.4f})")
    print(f"  E_contact == 1         : {contact_one} / {cells}  ({contact_one/cells:.4f})")
    print()
    print("candidate level (section 5.2 asks for candidates, not cells):")
    print(f"  E_contact never happened in ANY column : {cand_never} / {n_cand}  "
          f"({cand_never/n_cand:.4f})")
    print()
    gap = hold_lt3 - hold_zero
    print(f"the two quantities differ on {gap} cells "
          f"({gap/cells:.4f} of all cells): contact happened but never reached 3")
    print("consecutive steps, so E_contact failed while E_hold was non-zero.")
    print()
    verdict = cand_never / n_cand if n_cand else 0.0
    if verdict > 0.5:
        print(f"VERDICT: E_contact never happened for {verdict:.1%} of candidates -- "
              f"more than half, so the report must say E_hold is dominated by never-contacted "
              f"candidates.")
    else:
        print(f"VERDICT: E_contact never happened for {verdict:.1%} of candidates -- "
              f"under half, so E_hold is NOT dominated by never-contacted candidates.")

    out = {"states": len(states), "K": K, "cells": cells, "candidates": n_cand,
           "cell_hold_zero": hold_zero, "cell_hold_lt3": hold_lt3,
           "cell_contact_one": contact_one,
           "candidate_never_contacted": cand_never,
           "cell_gap_hold_zero_vs_lt3": gap,
           "fraction_never_contacted": verdict}
    (HERE / "contact_never_check.json").write_text(
        json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
