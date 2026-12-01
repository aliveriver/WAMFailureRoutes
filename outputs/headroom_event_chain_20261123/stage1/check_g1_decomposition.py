"""G1 passes on O^L = 0.097 with a lower bound of 0.021.  How much of that rests on one state?

G1's threshold is O^L >= 0.05 with a 95% lower bound above zero, and it passes.  But O^L is an
average over only the states that have a complete grid -- 8 of 30 at K=7 -- and an earlier note in
this directory recorded that the first three states carried most of the weight.  A gate that passes
because one state happened to separate its candidates is a different fact from one that passes
because separation is typical, and the report currently prints only the aggregate.

This decomposes O^L per state: each state's own contribution, its share of the total, and what the
gate would say if the largest contributor were removed.  Leave-one-state-out is not a substitute
for the clustered bootstrap -- which is the actual inference -- it is a fragility description, and
that is how it is labelled.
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
    design, info = R.build(HERE, protocol, MANIFEST,
                           str(HERE.parent / "stage0" / "events" / "initial_heights.json"))
    n_m = json.loads((HERE / "protocol_final.json").read_text())["configuration"]["n_M"]
    states = [s for s in protocol["order"]["M"][:n_m] if s in design["meta"]]
    K = design["columns_N"]
    gate = json.loads((HERE / "dryrun_gate.json").read_text())
    g1 = gate.get("G1") or {}
    print(f"K={K}  G1 point={g1.get('point')}  CI=[{g1.get('lo')}, {g1.get('hi')}]  "
          f"pass={g1.get('pass')}")
    print()

    per = []
    for s in states:
        n_c = design["meta"][s].get("n_candidates") or 4
        mat = np.full((n_c, K), np.nan)
        ok = True
        for c in range(n_c):
            for j in range(1, K + 1):
                v = design["columns"]["success"].get((s, c, j))
                if v is None:
                    ok = False
                    break
                mat[c, j - 1] = float(v)
            if not ok:
                break
        if not ok:
            continue
        # O^L for this state: leave-one-column-out selection, evaluated on the held-out column
        k = mat.shape[1]
        vals = []
        for j in range(k):
            others = [jj for jj in range(k) if jj != j]
            means = mat[:, others].mean(axis=1)
            best = np.flatnonzero(means == means.max())
            chosen = mat[best, j].mean()          # ties averaged, per section 5.3
            vals.append(chosen - mat[:, j].mean())
        per.append({"state": s, "ol": float(np.mean(vals)), "k": int(design["meta"][s]["k"])})

    per.sort(key=lambda r: -r["ol"])
    total = sum(r["ol"] for r in per)
    print(f"states with a complete grid: {len(per)}")
    print()
    print(f"{'state':40s} {'k':>2s} {'O^L':>8s} {'share':>8s} {'cumulative':>11s}")
    cum = 0.0
    for r in per:
        share = r["ol"] / total if total else float("nan")
        cum += share
        print(f"{r['state'][:40]:40s} {r['k']:2d} {r['ol']:8.4f} {share:8.3f} {cum:11.3f}")
    print()
    mean_ol = total / len(per) if per else None
    print(f"mean O^L across states = {mean_ol:.4f}")
    print()

    # fragility: drop the largest contributor and recompute the gate's point criterion
    print("leave-one-out on the gate's point criterion (>= 0.05):")
    fragile = []
    for r in per[:5]:
        rest = [x["ol"] for x in per if x["state"] != r["state"]]
        m = sum(rest) / len(rest) if rest else None
        verdict = "still passes" if (m is not None and m >= 0.05) else "FAILS the point criterion"
        marker = ""
        if m is not None and m < 0.05:
            marker = "  <<<"
            fragile.append(r["state"])
        print(f"  drop {r['state'][:38]:38s} -> mean O^L {m:.4f}  {verdict}{marker}")
    print()
    if fragile:
        print(f"Removing {len(fragile)} single state(s) drops the mean below the 0.05 threshold,")
        print(f"so G1's point criterion depends on {len(fragile)} observation(s).  The gate still")
        print(f"stands -- the bootstrap interval is the registered inference -- but the report")
        print(f"must say the margin is thin and name the state.")
    else:
        print("No single state removal drops the mean below 0.05, so the point criterion is not")
        print("carried by one observation.")
    print()
    print("This is a fragility description, not a test.  The registered inference is the")
    print("clustered bootstrap interval, which already accounts for between-source variation.")

    (HERE / "g1_decomposition.json").write_text(
        json.dumps({"K": K, "G1": g1, "per_state": per, "mean_ol": mean_ol,
                    "fragile_states": fragile}, indent=1, ensure_ascii=False) + "\n",
        encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
