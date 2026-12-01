"""Two things in the rho table that need checking before anyone quotes them.

1. E_hold's sigma2_c is 87.985 and sigma2_r is 126.100, against 0.017/0.031 for E_lift and
   0.055/0.046 for success.  E_hold is a COUNT OF STEPS, so its variance is on a different
   scale entirely.  rho is a ratio and therefore scale-free, which is why it can be tabled
   beside the binary labels at all -- but a reader scanning the sigma2 columns will see
   numbers four orders of magnitude apart and has to be told why, or will read it as an
   outlier rather than a unit difference.

2. E_lift's rho (0.643) is ABOVE success (0.455), which reverses the earlier interim
   reading.  If real, that means the event is MORE re-drawn than success on this tree --
   the opposite of the study's motivating hypothesis, and the opposite of what the pilot
   suggested.  A sign flip across readings deserves a direct look rather than a shrug.

This recomputes both from the design and prints the per-state components, so the table can be
traced to states instead of taken on faith.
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


def main():
    protocol = json.loads((HERE / "protocol.json").read_text())
    design, _ = R.build(HERE, protocol, MANIFEST,
                        str(HERE.parent / "stage0" / "events" / "initial_heights.json"))
    final = json.loads((HERE / "protocol_final.json").read_text())["configuration"]
    states = [s for s in protocol["order"]["M"][: final["n_M"]] if s in design["meta"]]

    print("scale check -- same rho, wildly different sigma2:")
    print(f"{'label':11s} {'rho':>7s} {'sigma2_c':>10s} {'sigma2_r':>10s} {'label range':>18s}")
    for label in ("success",) + A.EVENTS:
        comp = A.pooled_components(design, "M", label, states)
        vals = []
        for s in states:
            m = A.state_matrix(design, "M", label, s)
            if m is not None:
                vals.extend(m.ravel().tolist())
        rng = f"[{min(vals):.2f}, {max(vals):.2f}]" if vals else "-"
        rv = "      -" if comp["rho"] is None else f"{comp['rho']:7.3f}"
        print(f"{label:11s} {rv} "
              f"{comp['sigma2_c']:10.4f} {comp['sigma2_r']:10.4f} {rng:>18s}")

    print()
    print("rho is a RATIO of variance components, so it is scale-free: E_hold's sigma2 in")
    print("steps-squared does not make its rho incomparable.  But the table prints all four")
    print("sigma2 columns side by side, and 87.985 next to 0.017 looks like an outlier unless")
    print("the units are stated.")
    print()

    # per-state rho, computed directly so no helper field name can silently change shape
    print("per-state rho (success vs E_lift), only where both are defined:")
    print(f"{'state':28s} {'rho_succ':>9s} {'rho_lift':>9s} {'diff':>8s}")
    diffs = []
    for s in states:
        cs = A.pooled_components(design, "M", "success", [s])
        cl = A.pooled_components(design, "M", "E_lift", [s])
        rs, rl = cs.get("rho"), cl.get("rho")
        if rs is None or rl is None:
            continue
        diffs.append(rs - rl)
        print(f"{s[:28]:28s} {rs:9.3f} {rl:9.3f} {rs - rl:+8.3f}")
    if diffs:
        print()
        print(f"states where success is more stable (diff > 0): "
              f"{sum(1 for d in diffs if d > 0)} of {len(diffs)}")
        print(f"mean per-state diff = {np.mean(diffs):+.3f}")
        print()
        print("The pooled Delta-rho and the mean per-state difference answer different")
        print("questions and can disagree in sign; section 5.7 requires BOTH the pooled")
        print("point estimate >= 0.10 AND the within-state version > 0, so a pooled value")
        print("driven by state composition cannot pass on its own.")

    out = {"per_state": len(diffs),
           "success_more_stable": sum(1 for d in diffs if d > 0) if diffs else 0,
           "mean_diff": float(np.mean(diffs)) if diffs else None}
    (HERE / "rho_scale_check.json").write_text(
        json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
