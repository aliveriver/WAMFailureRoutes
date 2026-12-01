"""The r=0 class breakdown reports point estimates but no intervals.

Section 5.3 requires q, p_b, e_g and e_b 'each with an interval'.  The results file has the
points and nothing else, and rung 4 of the reason ladder is decided by whether q's 95% UPPER
BOUND is below 0.02 -- so the interval is not decoration, it is the input to a judgement.

The natural interval here is a clustered bootstrap over source_group, matching section 5.3's
statistics: candidates and states within a source are correlated, so a binomial interval over
candidate-columns would be far too narrow.  This resamples sources, recomputes the four rates,
and reports percentile intervals on the same 2000x195 scheme the rest of the analysis uses.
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
N_BOOT = 2000
SEED = 195


def rates(design, states):
    """q, p_b and the per-event rates; the function returns all labels at once."""
    return A.r0_class_breakdown(design, "M", states)


def main():
    protocol = json.loads((HERE / "protocol.json").read_text())
    design, _ = R.build(HERE, protocol, MANIFEST,
                        str(HERE.parent / "stage0" / "events" / "initial_heights.json"))
    final = json.loads((HERE / "protocol_final.json").read_text())["configuration"]
    states = [s for s in protocol["order"]["M"][: final["n_M"]] if s in design["meta"]]

    # group states by source so the bootstrap can resample sources, not states
    by_source = {}
    for s in states:
        src = design["meta"][s].get("source_group")
        by_source.setdefault(src, []).append(s)
    sources = sorted(by_source)
    print(f"M states {len(states)} across {len(sources)} sources")

    point_all = rates(design, states) or {}
    point = {"success": point_all, "E_lift": point_all, "E_drop": point_all}
    print()
    print("point estimates (cell level, all 30 states):")
    for label, got in point.items():
        if not got:
            continue
        print(f"  {label:8s} q={got['q']:.4f} p_b={got['p_b']:.4f} "
              f"e_g={got.get('e_g_E_lift', got.get('e_g_E_drop', float('nan')))} "
              f"e_b={got.get('e_b_E_lift', got.get('e_b_E_drop', float('nan')))}")

    rng = np.random.default_rng(SEED)
    # section 5.3 asks for q, p_b, e_g and e_b EACH with an interval, so all four are drawn.
    draws = {k: {"q": [], "p_b": [], "e_g": [], "e_b": []}
             for k in ("success", "E_lift", "E_drop")}
    for _ in range(N_BOOT):
        pick = rng.choice(len(sources), size=len(sources), replace=True)
        resampled = [s for i in pick for s in by_source[sources[i]]]
        got = A.r0_class_breakdown(design, "M", resampled)
        if not got:
            continue
        # 'success' is not an event, so it has no e_g/e_b of its own.  I first mapped it onto
        # the E_lift suffix, which printed identical rows for success and E_lift and made it
        # look as though the success label had an event rate.  Only real events get one.
        for label, suffix in (("success", None), ("E_lift", "E_lift"),
                              ("E_drop", "E_drop")):
            draws[label]["q"].append(got["q"])
            draws[label]["p_b"].append(got["p_b"])
            if suffix is None:
                continue
            draws[label]["e_g"].append(got.get("e_g_" + suffix))
            draws[label]["e_b"].append(got.get("e_b_" + suffix))

    print()
    print(f"clustered bootstrap over {len(sources)} sources, {N_BOOT} draws, seed {SEED}:")
    print(f"{'label':8s} {'q':>8s} {'q 95% CI':>20s} {'p_b':>8s} {'p_b 95% CI':>20s}")
    out = {}
    for label in ("success", "E_lift", "E_drop"):
        qs = np.array([v for v in draws[label]["q"] if v is not None])
        ps = np.array([v for v in draws[label]["p_b"] if v is not None])
        if not len(qs):
            print(f"{label:8s} no usable draws")
            continue
        q_ci = (float(np.percentile(qs, 2.5)), float(np.percentile(qs, 97.5)))
        p_ci = (float(np.percentile(ps, 2.5)), float(np.percentile(ps, 97.5)))
        eg = np.array([v for v in draws[label]["e_g"] if v is not None])
        eb = np.array([v for v in draws[label]["e_b"] if v is not None])
        eg_ci = ((float(np.percentile(eg, 2.5)), float(np.percentile(eg, 97.5)))
                 if len(eg) else (None, None))
        eb_ci = ((float(np.percentile(eb, 2.5)), float(np.percentile(eb, 97.5)))
                 if len(eb) else (None, None))
        print(f"{label:8s} {qs.mean():8.4f} [{q_ci[0]:7.4f}, {q_ci[1]:7.4f}] "
              f"{ps.mean():8.4f} [{p_ci[0]:7.4f}, {p_ci[1]:7.4f}]")
        if eg_ci[0] is not None:
            print(f"{'':8s} e_g {eg.mean():7.4f} [{eg_ci[0]:7.4f}, {eg_ci[1]:7.4f}] "
                  f"e_b {eb.mean():7.4f} [{eb_ci[0]:7.4f}, {eb_ci[1]:7.4f}]")
        out[label] = {"q": qs.mean(), "q_ci": q_ci, "p_b": ps.mean(), "p_b_ci": p_ci,
                      "e_g": float(eg.mean()) if len(eg) else None, "e_g_ci": eg_ci,
                      "e_b": float(eb.mean()) if len(eb) else None, "e_b_ci": eb_ci,
                      "draws": int(len(qs))}

    print()
    print("rung 4 of the reason ladder needs q's UPPER bound < 0.02:")
    for label, got in out.items():
        verdict = "below 0.02" if got["q_ci"][1] < 0.02 else "NOT below 0.02"
        print(f"  {label:8s} q upper = {got['q_ci'][1]:.4f}  -> {verdict}")
    print()
    print("The interval is clustered on source because candidates within a state are correlated")
    print("and states within a source more so; a binomial interval over candidate-columns would")
    print("be several times too narrow and would make rung 4 fire far too easily.")

    (HERE / "r0_breakdown_intervals.json").write_text(
        json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
