"""The two units of analysis must coincide when the grid IS complete.

Last round added require_full_grid so e_b can be read beside rho_L on the same states.
That fix is only trustworthy if the cell-level and grid-complete versions produce
identical numbers when every state has every column -- otherwise the parameter itself
would be changing the answer, and any difference we attributed to 'unit of analysis'
could have been a bug instead.

r=1..3 exist for the 8 pilot M states (4 candidates each), so restricting to K=3 and
those 8 states gives a genuinely complete grid.  Both versions must then agree exactly.
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path("/home/Data3/duankaidi/WAMFailureRoutes/headroom_event_chain_20261123/stage1")
sys.path.insert(0, str(HERE))
import analysis as A  # noqa: E402
import run_analysis as R  # noqa: E402


def main():
    protocol = json.loads((HERE / "protocol.json").read_text())
    design, info = R.build(HERE, protocol,
                           str(HERE.parent / "stage0" / "candidates.json"),
                           str(HERE.parent / "stage0" / "events" / "initial_heights.json"))

    # restrict to the first 3 columns so the pilot states have a complete grid
    full = design["columns_N"]
    trimmed = {label: {k: v for k, v in table.items() if k[2] <= 3}
               for label, table in design["columns"].items()}
    design["columns"] = trimmed
    design["columns_N"] = 3
    print(f"columns: {full} -> {design['columns_N']}")

    order = [s for s in A.order_states(design, "M") if s in design["meta"]]
    complete = [s for s in order
                if all(A.state_matrix(design, "M", label, s) is not None
                       for label in ("success",) + A.EVENTS)]
    print(f"M states with a complete K=3 grid: {len(complete)} of {len(order)}")
    if not complete:
        print("no complete states -- cannot run the check")
        return 1

    cell = A.r0_class_breakdown(design, "M", complete)
    grid = A.r0_class_breakdown(design, "M", complete, require_full_grid=True)

    keys = ("q", "p_b", "success_g", "e_g_E_contact", "e_b_E_contact",
            "e_g_E_lift", "e_b_E_lift", "e_g_E_hold", "e_b_E_hold",
            "e_g_E_drop", "e_b_E_drop")
    print()
    print(f"{'key':18s} {'cell-level':>12s} {'grid-complete':>14s} {'delta':>10s}")
    worst = 0.0
    for key in keys:
        a, b = cell.get(key), grid.get(key)
        if a is None or b is None:
            same = (a is None) == (b is None)
            print(f"{key:18s} {str(a):>12s} {str(b):>14s} {'n/a' if same else 'DIFFER':>10s}")
            if not same:
                worst = float("inf")
            continue
        d = abs(a - b)
        worst = max(worst, d)
        print(f"{key:18s} {a:12.6f} {b:14.6f} {d:10.2e}")

    print()
    print(f"states used: cell={cell['states_used']} grid={grid['states_used']}")
    print(f"largest absolute difference across every reported rate: {worst:.3e}")
    ok = worst < 1e-12 and cell["states_used"] == grid["states_used"]
    print()
    print("the two units coincide on a complete grid:", ok)
    print("(if this failed, the require_full_grid parameter would itself be altering")
    print(" the estimate, and the earlier difference could not be blamed on the unit)")

    out = {"columns": 3, "complete_states": len(complete),
           "cell_states": cell["states_used"], "grid_states": grid["states_used"],
           "max_abs_diff": (None if worst == float("inf") else worst), "pass": bool(ok)}
    (HERE / "units_convergence_check.json").write_text(
        json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
