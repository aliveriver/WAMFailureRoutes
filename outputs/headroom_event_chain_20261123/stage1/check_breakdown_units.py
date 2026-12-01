"""Show the two units of analysis side by side, and which one pairs with rho.

r0_class_breakdown counts candidate-column cells, so a state whose 6th..8th columns are
still being written still contributes its first five.  pooled_components needs a complete
state grid and drops that state.  On uneven K those cover different states, and section
5.2's pairing rule requires that rho_success and rho_L be compared on the SAME subset --
so e_b must come from the grid-complete version to sit beside rho_L at all.

This prints both, with the state counts, so the difference is visible rather than
discovered later in a report.
"""
import json
import sys
from pathlib import Path

HERE = Path("/home/Data3/duankaidi/WAMFailureRoutes/headroom_event_chain_20261123/stage1")
sys.path.insert(0, str(HERE))
import analysis as A  # noqa: E402
import run_analysis as R  # noqa: E402


def main():
    protocol = json.loads((HERE / "protocol.json").read_text())
    design, info = R.build(HERE, protocol,
                           str(HERE.parent / "stage0" / "candidates.json"),
                           str(HERE.parent / "stage0" / "events" / "initial_heights.json"))
    states = [s for s in A.order_states(design, "M") if s in design["meta"]]
    K = design["columns_N"]
    print(f"M states ordered: {len(states)}   columns on disk: K={K}")
    print()

    cell = A.r0_class_breakdown(design, "M", states)
    grid = A.r0_class_breakdown(design, "M", states, require_full_grid=True)
    pooled = A.pooled_components(design, "M", "success", states)

    print(f"{'':22s} {'cell-level':>12s} {'grid-complete':>14s}")
    print(f"{'states used':22s} {len(states):12d} {grid['states_used']:14d}")
    print(f"{'pooled_components used':22s} {'':12s} {pooled.get('states_used'):14d}")
    print()
    for key in ("q", "p_b", "success_g", "e_g_E_contact", "e_b_E_contact",
                "e_g_E_lift", "e_b_E_lift"):
        a, b = cell.get(key), grid.get(key)
        fa = "None" if a is None else f"{a:.4f}"
        fb = "None" if b is None else f"{b:.4f}"
        print(f"{key:22s} {fa:>12s} {fb:>14s}")

    print()
    cells_g = cell["n_columns"]["1"]["success"]
    cells_b = cell["n_columns"]["0"]["success"]
    print(f"candidate-column cells: good class {cells_g}, bad class {cells_b}")
    cells_g2 = grid["n_columns"]["1"]["success"]
    cells_b2 = grid["n_columns"]["0"]["success"]
    print(f"grid-complete cells   : good class {cells_g2}, bad class {cells_b2}")

    agree = (grid["states_used"] == pooled.get("states_used"))
    print()
    print(f"grid-complete state count equals pooled_components' : {agree}")
    print("that equality is what makes e_b comparable to rho_L on the same subset.")

    out = {"K": K, "cell_level": cell, "grid_complete": grid,
           "pooled_states_used": pooled.get("states_used"),
           "paired": bool(agree)}
    (HERE / "breakdown_units.json").write_text(
        json.dumps(out, indent=1, ensure_ascii=False, default=float) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
