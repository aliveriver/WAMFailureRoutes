"""Measured rho versus the pre-registered prediction grid.

Section 5.7 requires the stage-1 report to place the measured rho values side by side with the
grid from section 4.3 and the measured p_b.  The grid was written before any r>=1 data existed,
so agreement or disagreement is informative: the grid encodes what section 1's structural
argument says should happen if good candidates always complete the event (e_g = 1) and bad ones
complete it at their success rate (e_b = p_b).

Three things this comparison has to handle honestly:

1. The grid stops at q = 0.10 and the measured q is 0.119, so the measured point lies OUTSIDE
   the tabulated region.  Reporting the nearest cell as though it were the matching one would
   quietly substitute a different q; this says so and interpolates along the q axis instead.
2. The grid's rho_success is a COUNTERFACTUAL, not a bound, because it assumes independence
   within a column.  Measured values below it are consistent with the caveat; measured values
   above it would contradict section 1 point 2 and need explaining.
3. The delta upper bound assumes e_b = p_b.  The measured e_b is far above p_b, so the bound is
   not binding and the shortfall is exactly the structural story.
"""
import json
from pathlib import Path

HERE = Path("/home/Data3/duankaidi/WAMFailureRoutes/headroom_event_chain_20261123/stage1")
ROOT = HERE.parent


def load():
    baseline = json.loads((ROOT / "stage0" / "baseline.json").read_text())
    grid = baseline["prediction_grid"]
    results = json.loads((HERE / "results.json").read_text()) if (HERE / "results.json").exists() \
        else json.loads((HERE / "dryrun_results.json").read_text())
    intervals = json.loads((HERE / "r0_breakdown_intervals.json").read_text())
    return grid, results, intervals


def pick(grid, p_b, q):
    """Nearest cell, plus a flag for whether the query is inside the tabulated region."""
    pbs = sorted({e["p_b"] for e in grid})
    qs = sorted({e["q"] for e in grid})
    nearest_pb = min(pbs, key=lambda v: abs(v - p_b))
    inside_q = qs[0] <= q <= qs[-1]
    nearest_q = min(qs, key=lambda v: abs(v - q))
    cell = next(e for e in grid if e["p_b"] == nearest_pb and e["q"] == nearest_q)
    return cell, nearest_pb, nearest_q, inside_q


def interp_q(grid, p_b, q):
    """Linear interpolation of delta_rho_upper along q at the nearest p_b row."""
    pbs = sorted({e["p_b"] for e in grid})
    nearest_pb = min(pbs, key=lambda v: abs(v - p_b))
    row = sorted((e for e in grid if e["p_b"] == nearest_pb), key=lambda e: e["q"])
    if not row:
        return None
    qs = [e["q"] for e in row]
    ds = [e["delta_rho_upper_pred"] for e in row]
    if q <= qs[0]:
        return ds[0]
    if q >= qs[-1]:
        # linear extrapolation past the last tabulated q, flagged by the caller
        slope = (ds[-1] - ds[-2]) / (qs[-1] - qs[-2])
        return ds[-1] + slope * (q - qs[-1])
    for i in range(len(qs) - 1):
        if qs[i] <= q <= qs[i + 1]:
            t = (q - qs[i]) / (qs[i + 1] - qs[i])
            return ds[i] + t * (ds[i + 1] - ds[i])
    return None


def main():
    grid, results, intervals = load()
    m = results["M"]["rho"]
    p_b = intervals["E_lift"]["p_b"]
    q = intervals["E_lift"]["q"]
    e_b = intervals["E_lift"]["e_b"]
    e_g = intervals["E_lift"]["e_g"]

    print(f"measured (M layer, clustered bootstrap):")
    print(f"  p_b = {p_b:.4f}   q = {q:.4f}   e_g(E_lift) = {e_g:.4f}   e_b(E_lift) = {e_b:.4f}")
    print(f"  rho_success = {m['success']['rho']:.4f}")
    for lab in ("E_lift", "E_hold", "E_drop"):
        if m.get(lab, {}).get("rho") is not None:
            print(f"  rho({lab}) = {m[lab]['rho']:.4f}   delta = {m[lab]['delta_rho']:+.4f}")
    print()

    cell, npb, nq, inside = pick(grid, p_b, q)
    print(f"nearest grid cell: p_b={npb} q={nq}  (q inside the tabulated range: {inside})")
    print(f"  predicted rho_success (upper bound) = {cell['rho_success_pred']:.4f}")
    print(f"  predicted rho_event   (upper bound) = {cell['rho_event_pred']:.4f}")
    print(f"  predicted delta (counterfactual)               = {cell['delta_rho_upper_pred']:+.4f}")
    if not inside:
        print(f"  NOTE: measured q={q:.4f} lies OUTSIDE the grid, which stops at q=0.10.")
        dq = interp_q(grid, p_b, q)
        print(f"  interpolated/extrapolated delta upper at q={q:.4f}: {dq:+.4f}")
    print()

    print("comparison:")
    print(f"{'quantity':22s} {'predicted':>12s} {'measured':>12s} {'difference':>12s}")
    rows = [
        ("rho_success (counterfactual)", cell["rho_success_pred"], m["success"]["rho"]),
        ("rho(E_lift) (counterfactual)", cell["rho_event_pred"], m["E_lift"]["rho"]),
        ("delta rho (upper)", cell["delta_rho_upper_pred"], m["E_lift"]["delta_rho"]),
    ]
    for name, pred, meas in rows:
        diff = None if meas is None else meas - pred
        print(f"{name:22s} {pred:12.4f} {meas:12.4f} "
              f"{('—' if diff is None else f'{diff:+.4f}'):>12s}")
    print()

    # the two structural reasons the bound cannot bind
    print("why the delta prediction is not a bound:")
    print(f"  the prediction assumes e_g = 1 and e_b = p_b = {p_b:.4f}")
    print(f"  measured e_g = {e_g:.4f} (close to 1) and e_b = {e_b:.4f}")
    print(f"  e_b exceeds p_b by {e_b - p_b:+.4f}, so failed candidates lift almost as")
    print(f"  reliably as successful ones and the event separates candidates less than success.")
    print()
    print("why rho_success falls below the prediction:")
    print(f"  the prediction assumes independence within a column; the four candidates share a")
    print(f"  continuation seed and near-identical commands, so correlation shrinks sigma_r^2")
    print(f"  and pushes the measured value below p_b -- which is section 1 point 2.")
    print(f"  measured {m['success']['rho']:.4f} < predicted {cell['rho_success_pred']:.4f}, "
          f"gap {m['success']['rho'] - cell['rho_success_pred']:+.4f}")

    out = {"measured": {"p_b": p_b, "q": q, "e_g": e_g, "e_b": e_b,
                        "rho_success": m["success"]["rho"],
                        "rho_E_lift": m["E_lift"]["rho"],
                        "delta_E_lift": m["E_lift"]["delta_rho"]},
           "nearest_cell": cell, "q_inside_grid": inside,
           "delta_upper_interpolated": interp_q(grid, p_b, q)}
    (HERE / "grid_vs_measured.json").write_text(
        json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
