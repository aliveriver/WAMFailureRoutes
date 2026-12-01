"""How many candidate-columns does q_hat actually rest on at K=8?

BUGFIX_rung4.md estimated about 90 and concluded rung 4 was effectively unreachable
at the M layer.  That estimate looks like it forgot the K factor: q_hat is computed
over candidate x COLUMN cells, so each r=0-success candidate contributes K values,
not one.  This computes the real number from the frozen frame and the frozen K, and
says whether the Wilson bound can actually clear 0.02.
"""
import json
import sys
from pathlib import Path

HERE = Path("/home/Data3/duankaidi/WAMFailureRoutes/headroom_event_chain_20261123/stage1")
sys.path.insert(0, str(HERE))
import gate as G  # noqa: E402

MANIFEST = HERE.parent / "stage0" / "candidates.json"
FINAL = json.loads((HERE / "protocol_final.json").read_text())["configuration"]


def main():
    index = json.loads(MANIFEST.read_text())
    by_state = {}
    for row in index:
        by_state.setdefault(row["state_id"], []).append(row)

    K = FINAL["K"]
    k_counts = {"M": 0, "F": 0, "S": 0}
    good_cells = {"M": 0, "F": 0, "S": 0}
    bad_cells = {"M": 0, "F": 0, "S": 0}
    n_states = {"M": 0, "F": 0, "S": 0}
    for state_id, rows in by_state.items():
        n_c = len(rows)
        k = sum(1 for r in rows if r["success"])
        layer = "S" if k == n_c else ("F" if k == 0 else "M")
        n_states[layer] += 1
        if layer != "M":
            continue
        good_cells["M"] += k * K
        bad_cells["M"] += (n_c - k) * K

    print(f"frozen K = {K}")
    print(f"frame states: M={n_states['M']} F={n_states['F']} S={n_states['S']}")
    print()
    print(f"M layer r=0-success candidate-COLUMNS : {good_cells['M']}")
    print(f"M layer r=0-failure candidate-COLUMNS : {bad_cells['M']}")
    print()

    # what q_hi does the Wilson bound give at this n, for a few observed q?
    print("achievable q_upper at n =", good_cells["M"])
    for q_obs in (0.0, 0.005, 0.01, 0.02, 0.05, 0.08, 0.10):
        n = good_cells["M"]
        successes = round((1.0 - q_obs) * n)
        lower = G._wilson_lower(successes, n)
        q_hi = None if lower is None else 1.0 - lower
        print(f"  q_obs={q_obs:.3f} -> q_hi={q_hi:.4f}  below 0.02: {q_hi is not None and q_hi < 0.02}")

    print()
    n = good_cells["M"]
    if n:
        lower_zero = G._wilson_lower(n, n)          # q_obs = 0 exactly
        q_hi_zero = 1.0 - lower_zero
        verdict = ("REACHABLE" if q_hi_zero < 0.02 else "NOT reachable")
        print(f"with q_obs = 0 and n = {n}: q_hi = {q_hi_zero:.4f} -> rung 4 {verdict}")
        print()
        print("BUGFIX_rung4.md claimed n ~ 90 and rung 4 'effectively unreachable';")
        print(f"the real n is {n}, so that conclusion was wrong by a factor of K={K}.")

    out = {"K": K, "states": n_states,
           "good_cells_M": good_cells["M"], "bad_cells_M": bad_cells["M"],
           "q_hi_at_zero": (1.0 - G._wilson_lower(n, n)) if n else None}
    (HERE / "q_budget.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
