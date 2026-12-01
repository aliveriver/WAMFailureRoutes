"""Does rho(E_lift)=0.774 contradict the grid's 0.654, or follow from the measured e_b?

The grid's rho_event column is computed under e_g = 1 and e_b = p_b.  Measured e_b is 0.807
against p_b 0.616, so the grid's assumption is badly wrong for this event: failed candidates lift
far more often than they succeed, which makes the event separate candidates LESS than success
does.  Less candidate separation in the event means a larger share of its candidate-specific
variance is redrawn, so rho_L rises -- in the direction of the measured 0.774.

If that reasoning is right, plugging the MEASURED e_g and e_b into the same decomposition the
grid uses must reproduce 0.774 without any free parameter.  If it does not, the grid is not the
thing being contradicted and something else is going on.

The grid's decomposition, per section 5.3:
    within a state, candidate c has rate p_c and the per-column label is Bernoulli(p_c)
    sigma_c^2 = sample variance of p_c (divide by K_c-1)
    sigma_r^2 = mean_c p_c (1 - p_c)
    rho       = sigma_r^2 / (sigma_c^2 + sigma_r^2)
pooled across states with equal weights, components pooled BEFORE the ratio.

For a necessary-condition event with good-candidate rate e_g and bad-candidate rate e_b, the p_c
vector is e_g for the r=0 winners and e_b for the r=0 losers, so both components are determined.
"""
import json
from itertools import product
from pathlib import Path

HERE = Path("/home/Data3/duankaidi/WAMFailureRoutes/headroom_event_chain_20261123/stage1")


def components(rates, Kc):
    """sigma_c^2 and sigma_r^2 for one state given the candidate rates."""
    n = len(rates)
    mean = sum(rates) / n
    var_c = sum((r - mean) ** 2 for r in rates) / (Kc - 1)
    var_r = sum(r * (1 - r) for r in rates) / n
    return var_c, var_r


def pooled(mix, winners_rate, losers_rate):
    """Pool components across the M layer's k-composition, then take the ratio."""
    sc = sr = 0.0
    for k, count in mix.items():
        rates = [winners_rate] * k + [losers_rate] * (4 - k)
        c, r = components(rates, 4)
        sc += count * c
        sr += count * r
    total = sum(mix.values())
    sc /= total
    sr /= total
    return sc, sr, (sr / (sc + sr) if (sc + sr) > 0 else None)


def main():
    baseline = json.loads((HERE.parent / "stage0" / "baseline.json").read_text())
    grid = baseline["prediction_grid"]
    iv = json.loads((HERE / "r0_breakdown_intervals.json").read_text())["E_lift"]
    results = json.loads((HERE / "dryrun_results.json").read_text())["M"]["rho"]
    measured_rho = results["E_lift"]["rho"]

    p_b, q = iv["p_b"], iv["q"]
    e_g, e_b = iv["e_g"], iv["e_b"]
    # the M layer's actual k composition: 24 k=3, 3 k=2, 3 k=1
    mix = {3: 24, 2: 3, 1: 3}
    print(f"measured: q={q:.4f}  p_b={p_b:.4f}  e_g={e_g:.4f}  e_b={e_b:.4f}")
    print(f"measured rho(E_lift) = {measured_rho:.4f}")
    print()

    # what the grid tabulates at the nearest cell
    cell = next(e for e in grid if e["p_b"] == 0.6 and e["q"] == 0.10)
    print(f"grid cell p_b=0.6 q=0.10 (assumes e_g=1, e_b=p_b):")
    print(f"  rho_event = {cell['rho_event_pred']:.4f}")
    print()

    print("same decomposition, but with the MEASURED e_g and e_b:")
    sc, sr, rho = pooled(mix, e_g, e_b)
    print(f"  sigma_c^2 = {sc:.5f}   sigma_r^2 = {sr:.5f}   rho = {rho:.4f}")
    print(f"  measured rho = {measured_rho:.4f}   difference = {rho - measured_rho:+.4f}")
    print()

    # and the same for success, as a control: does the machinery reproduce that too?
    sc_s, sr_s, rho_s = pooled(mix, 1 - q, p_b)
    print("control, success label with measured q and p_b:")
    print(f"  sigma_c^2 = {sc_s:.5f}   sigma_r^2 = {sr_s:.5f}   rho = {rho_s:.4f}")
    print(f"  measured rho(success) = {results['success']['rho']:.4f}   "
          f"difference = {rho_s - results['success']['rho']:+.4f}")
    print()

    print("verdict:")
    if abs(rho - measured_rho) < 0.10:
        print(f"  The measured e_b reproduces rho(E_lift) to within "
              f"{abs(rho - measured_rho):.3f}.  So 0.774 does not contradict the grid --")
        print(f"  it contradicts the grid's ASSUMPTION e_b = p_b, which the data rejects")
        print(f"  (e_b {e_b:.3f} vs p_b {p_b:.3f}).  The tabulated rho_event is a prediction at")
        print(f"  a particular e_b, not an upper bound.  Calling it one was wrong.")
    else:
        print(f"  Measured e_b does NOT reproduce the measured rho "
              f"(gap {abs(rho - measured_rho):.3f}); so something beyond e_b is at work and")
        print(f"  the excess over the grid needs a different explanation.")

    out = {"measured": {"p_b": p_b, "q": q, "e_g": e_g, "e_b": e_b,
                        "rho_E_lift": measured_rho, "rho_success": results["success"]["rho"]},
           "grid_cell": cell,
           "predicted_with_measured": {"sigma2_c": sc, "sigma2_r": sr, "rho": rho},
           "predicted_success": {"sigma2_c": sc_s, "sigma2_r": sr_s, "rho": rho_s}}
    (HERE / "grid_e_b_reconciliation.json").write_text(
        json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
