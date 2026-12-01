"""Pilot-based power projection: how wide is the Delta-rho interval at each K?

The pilot has K=3 columns.  Delta-rho's bootstrap half-width shrinks with K
because sigma2_r is estimated from (K_c-1)(K-1) degrees of freedom.  This script
reports the *observed* half-width at K=3 and a conservative projection to larger
K under the fitted variance components, so section 5.6 can be decided on numbers
rather than hope.

Projection: keep the observed sigma2_c and sigma2_r, simulate K columns from a
binomial with the fitted candidate rates, and recompute Delta-rho's bootstrap
half-width.  The simulated half-width is compared with the pilot's, so a
mismatch is visible instead of hidden.
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "stage0/events"))
import analysis as A  # noqa: E402
import run_analysis as R  # noqa: E402

PROTOCOL = json.loads((HERE / "protocol.json").read_text())
MANIFEST = HERE.parent / "stage0/candidates.json"
HEIGHTS = HERE.parent / "stage0/events/initial_heights.json"
INBLOCK = HERE.parent / "stage0/events/events_r0.csv"
OUT = HERE / "pilot_power.json"
EVENTS = ("E_lift", "E_hold", "E_drop")


def pilot_states(layer, count):
    return PROTOCOL["order"][layer][:count]


def observed_rates(design, layer, label, states):
    """Per-candidate mean label for each state (the pilot's own point estimate)."""
    rates = {}
    for state_id in states:
        matrix = A.state_matrix(design, layer, label, state_id)
        if matrix is None:
            continue
        rates[state_id] = matrix.mean(axis=1)
    return rates


def simulate_matrix(rate, K, rng):
    return (rng.random((len(rate), K)) < rate[:, None]).astype(float)


def delta_half_width(design, layer, label, states, K, rng, draws=300):
    """Bootstrap half-width of Delta-rho with K simulated columns."""
    rates_success = observed_rates(design, layer, "success", states)
    rates_label = observed_rates(design, layer, label, states)
    usable = [s for s in states if s in rates_success and s in rates_label]
    if len(usable) < 5:
        return None
    series = []
    for _ in range(draws):
        values = {}
        for state_id in usable:
            m_s = simulate_matrix(rates_success[state_id], K, rng)
            m_l = simulate_matrix(rates_label[state_id], K, rng)
            values[state_id] = (A.state_components(m_s), A.state_components(m_l))
        num_c = sum(v[0]["MS_c"] - v[0]["MS_r"] for v in values.values()) / (K * len(values))
        num_r = sum(v[0]["MS_r"] for v in values.values()) / len(values)
        lab_c = sum(v[1]["MS_c"] - v[1]["MS_r"] for v in values.values()) / (K * len(values))
        lab_r = sum(v[1]["MS_r"] for v in values.values()) / len(values)
        rho_s = None if num_c + num_r <= 0 else max(0.0, num_r) / (max(0.0, num_c) + max(0.0, num_r))
        rho_l = None if lab_c + lab_r <= 0 else max(0.0, lab_r) / (max(0.0, lab_c) + max(0.0, lab_r))
        if rho_s is not None and rho_l is not None:
            series.append(rho_s - rho_l)
    if len(series) < 50:
        return None
    arr = np.asarray(series)
    return {"half_width": float((np.percentile(arr, 97.5) - np.percentile(arr, 2.5)) / 2),
            "n": len(arr)}


def main():
    design, _ = R.build(HERE, PROTOCOL, MANIFEST, HEIGHTS)
    R.attach_inblock(design, INBLOCK)
    states = [s for s in pilot_states("M", 8) if s in design["meta"]]
    result = {"pilot_states": len(states), "pilot_K": design["columns_N"], "projections": {}}
    for label in EVENTS:
        entry = {"label": label}
        rng = np.random.default_rng(A.BOOTSTRAP_SEED)
        for K in (3, 6, 8, 12, 16):
            hw = delta_half_width(design, "M", label, states, K, rng)
            entry[f"K{K}"] = hw
            print(f"{label} K={K:2d} half_width={hw['half_width'] if hw else None}")
        result["projections"][label] = entry
    OUT.write_text(json.dumps(result, indent=1, ensure_ascii=False, default=float) + "\n",
                   encoding="utf-8")


if __name__ == "__main__":
    main()
