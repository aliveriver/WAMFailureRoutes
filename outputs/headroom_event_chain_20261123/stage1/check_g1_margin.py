"""How stable is G1's lower bound? It sits barely above zero at K=5.

G1 needs O^L >= 0.05 in point estimate AND a bootstrap lower bound above 0.  On the K=5
tree the point estimate is 0.100 and the interval is [0.0167, 0.200]: the point clears the
0.05 floor comfortably but the lower bound clears zero by only 0.0167.

That margin is worth knowing before the frozen run, because the lower bound is a
percentile of a bootstrap distribution over states, and M has 30 states from a limited set
of source groups.  If a handful of states carry the estimate, the lower bound is fragile
and G1 could flip on the full K=8 data through resampling noise rather than through
anything changing about the candidates.

This reports the bootstrap distribution and how much of O^L comes from the largest
contributors, so the margin is visible rather than assumed.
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
    design, info = R.build(HERE, protocol, MANIFEST,
                           str(HERE.parent / "stage0" / "events" / "initial_heights.json"))
    final = json.loads((HERE / "protocol_final.json").read_text())["configuration"]
    states = [s for s in protocol["order"]["M"][: final["n_M"]] if s in design["meta"]]

    print(f"K used = {design['columns_N']}, M states = {len(states)}")
    head = A.pooled_headroom(design, "M", states)
    print(f"O1 = {head['O1']:.6f}   Oin = {head['Oin']:.6f}   OL = {head['OL']:.6f}")
    print(f"states_used = {head['states_used']} of {head['states_expected']}, "
          f"weight_used = {head['weight_used']:.4f}")
    print()

    rng = np.random.default_rng(A.BOOTSTRAP_SEED)
    series = []
    for _ in range(A.BOOTSTRAP_N):
        drawn = A.stratified_bootstrap_indices(design, "M", rng, states)
        value = A.pooled_headroom(design, "M", drawn)["OL"]
        series.append(np.nan if value is None else value)
    arr = np.asarray(series, dtype=float)
    valid = arr[~np.isnan(arr)]
    print(f"bootstrap draws: {len(arr)}, usable: {len(valid)}")
    for q in (0.5, 2.5, 5, 10, 25, 75, 90, 95, 97.5):
        print(f"  q{q:<5} = {np.percentile(valid, q):+.6f}")
    print()
    share_positive = float((valid > 0).mean())
    share_above_005 = float((valid >= 0.05).mean())
    print(f"share of draws with OL > 0    : {share_positive:.4f}")
    print(f"share of draws with OL >= 0.05: {share_above_005:.4f}")
    print()

    # who carries O^L: the per-state contribution
    per_state = head.get("per_state") or {}
    if per_state:
        values = {}
        for sid, item in per_state.items():
            v = item.get("OL") if isinstance(item, dict) else item
            if v is not None:
                values[sid] = float(v)
        items = sorted(values.items(), key=lambda kv: -abs(kv[1]))
        total = sum(values.values())
        print("per-state O^L contributions (largest first):")
        for sid, value in items[:8]:
            share = value / total if total else 0.0
            print(f"  {sid[:22]}  {value:+.4f}  share {share:+.3f}")
        print()
        print(f"states contributing: {len(values)} of {head['states_expected']}")
        if len(items) >= 3 and total:
            top3 = sum(v for _, v in items[:3])
            print(f"top 3 states carry {top3/total:+.3f} of the summed O^L")
            print("a high share means the lower bound rests on few states and is fragile")
    else:
        print("per_state not stored by pooled_headroom; cannot attribute")

    out = {"K": design["columns_N"], "states": len(states),
           "O1": head["O1"], "OL": head["OL"],
           "lo": float(np.percentile(valid, 2.5)), "hi": float(np.percentile(valid, 97.5)),
           "share_positive": share_positive, "share_above_0.05": share_above_005,
           "draws": len(valid)}
    (HERE / "g1_margin.json").write_text(
        json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
