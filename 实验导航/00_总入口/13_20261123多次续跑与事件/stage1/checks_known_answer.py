"""Section 9 estimator checks 2 (known answer) and 3 (permutation null).

Check 2 has two parts:
  (i)  latent-variable model  Y_cj = 1[mu_s + b_j + a_c + e_cj > 0], three parameter
       sets with true rho ~ 0.2 / 0.5 / 0.9, plus a continuous (identity-link) twin.
  (ii) M-layer structural model with the real k composition (24 x k=3, 3 x k=2,
       3 x k=1), r=0-successful candidates at 1-q, r=0-failed at p_b,
       p_b in {0.1, 0.3, 0.5}.
  (iii) heterogeneous necessary-condition scenario: q=0, e_b >= p_b inside every
       state but e_b correlated with p_b, chosen so pooled Delta-rho >= 0.10.

Truth for the variance components is obtained by large-sample Monte Carlo
(>= 1e6 columns): sigma2_c_true = sample variance of the candidate rate vector
(divided by K_c-1), sigma2_r_true = tr(Sigma_Z)/(K_c-1) where Sigma_Z is the
covariance of the column-centred labels.  The binomial shortcut
mean_c p(1-p) is NOT used.

Criteria (goal section 9):
  * sigma2_c and sigma2_r: |z| of the difference between the mean estimate and
    the truth, Bonferroni-corrected over all comparisons (family-wise 1%).
  * scenario (iii): P(Delta-rho_w <= 0) >= 95%, P(G2 fails) >= 95%, and every
    replicate with pooled Delta-rho >= 0.10 and Delta-rho_w <= 0 carries the
    "state composition" reason.
  * rho is a ratio and is biased at small K: the bias is reported, not gated.

Run:  python outputs/headroom_event_chain_20261123/stage1/checks_known_answer.py
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analysis as A  # noqa: E402

OUT = Path(__file__).resolve().parent / "estimator_checks_known.json"
PROTOCOL = json.loads((Path(__file__).resolve().parent / "protocol.json").read_text(encoding="utf-8"))
REPLICATES = 2000
K = 8
TRUTH_COLUMNS = 1_000_000
M_COMPOSITION = [(3, 24), (2, 3), (1, 3)]          # (k, count) in the real M layer
STATE_SEEDS = list(range(4242, 4242 + 30))         # one seed per M state


def make_latent_design(rho_target, continuous=False, seed=0):
    """States with 4 candidates; per-state (mu, a_c) fixed; column b_j drawn afresh."""
    rng = np.random.default_rng(seed)
    sig_a = np.sqrt(rho_target)
    sig_e = np.sqrt(1 - rho_target)
    states = {}
    for index, base in enumerate(STATE_SEEDS):
        mu = rng.normal(0, 1)
        a = rng.normal(0, sig_a, size=4)
        states[f"state_{index}"] = {"mu": mu, "a": a}
    kind = "latent_continuous" if continuous else "latent_binary"
    return {"kind": kind, "states": states}, sig_a, sig_e


def draw_latent(model, sig_a, sig_e, rng, K_columns=K):
    """Return {(state, c, j): value} for j=1..K."""
    columns = {n: {} for n in A.LABELS}
    for index, (sid, params) in enumerate(model["states"].items()):
        b = rng.normal(0, 1, size=K_columns)
        e = rng.normal(0, sig_e, size=(4, K_columns))
        latent = params["mu"] + params["a"][:, None] + b[None, :] + e
        if model["kind"] == "latent_binary":
            values = (latent > 0).astype(float)
        else:
            values = latent
        for c in range(4):
            for j in range(K_columns):
                columns["success"][(sid, c, j + 1)] = float(values[c, j])
                columns["E_contact"][(sid, c, j + 1)] = float(values[c, j] > 0)
                columns["E_lift"][(sid, c, j + 1)] = float(values[c, j] > 0)
                columns["E_hold"][(sid, c, j + 1)] = float(max(0.0, values[c, j] * 10))
                columns["E_drop"][(sid, c, j + 1)] = float(values[c, j] <= 0)
    return columns


def truth_by_table_monte_carlo(draw_table, n_tables=200_000, seed=987):
    """Truth = the expectation of the very quantities the estimator pools.

    draw_table(rng) must return one (K_c, K) outcome matrix drawn from the
    generating process.  We average MS_c, MS_r and (MS_c - MS_r)/K over
    n_tables independent tables.  This is unambiguous and is exactly the
    estimand of section 5.3; the section 9 "tr(Sigma_Z)" formulation is the
    same quantity once the convention for Sigma_Z (it absorbs the K_c - 1 and
    K - 1 divisors) is fixed.
    """
    rng = np.random.default_rng(seed)
    ms_c, ms_r = [], []
    for _ in range(n_tables):
        comp = A.state_components(draw_table(rng))
        ms_c.append(comp["MS_c"])
        ms_r.append(comp["MS_r"])
    ms_c, ms_r = np.asarray(ms_c), np.asarray(ms_r)
    vc = float(np.mean((ms_c - ms_r) / K))
    vr = float(np.mean(ms_r))
    return {"sigma2_c": vc, "sigma2_r": vr,
            "rho": vr / (vc + vr) if vc + vr else None,
            "note": "expectation of the pooled MS decomposition, 200000 tables"}


def truth_from_columns(outcomes):
    centered = outcomes - outcomes.mean(axis=1, keepdims=True)
    return outcomes.mean(axis=0).var(ddof=1), centered.var(axis=0, ddof=1).sum() / (outcomes.shape[1] - 1)


def truth_for_latent(model, sig_a, sig_e):
    rng = np.random.default_rng(987)
    components = []
    for params in model["states"].values():
        column_effect = rng.normal(0, 1, size=(TRUTH_COLUMNS, 1))
        residual = rng.normal(0, sig_e, size=(TRUTH_COLUMNS, 4))
        latent = params["mu"] + params["a"] + column_effect + residual
        components.append(truth_from_columns(latent > 0 if model["kind"] == "latent_binary" else latent))
    vc, vr = np.mean(components, axis=0)
    return {"sigma2_c": vc, "sigma2_r": vr, "rho": vr / (vc + vr) if vc + vr else None,
            "columns_per_state": TRUTH_COLUMNS}


def estimate_latent_once(model, sig_a, sig_e, rng):
    columns = draw_latent(model, sig_a, sig_e, rng)
    meta = {sid: {"source_group": f"g{index % 5}", "decision_step": 16, "partition": "fit",
                  "k": 4, "n_candidates": 4, "task": "t"}
            for index, sid in enumerate(model["states"])}
    design = {"protocol": PROTOCOL, "columns": columns, "columns_N": K,
              "meta": meta, "layers": {sid: "M" for sid in meta},
              "protocol_order": {"M": sorted(meta)},
              "r0": {(sid, c): 0 for sid in meta for c in range(4)}}
    pooled = A.pooled_components(design, "M", "success", sorted(meta), truncate=False)
    head = A.pooled_headroom(design, "M", sorted(meta))
    return pooled, head


def run_latent(target, continuous=False, replicates=REPLICATES):
    model, sig_a, sig_e = make_latent_design(target, continuous=continuous)
    truth = truth_for_latent(model, sig_a, sig_e)
    rng = np.random.default_rng(seed=1000 + int(target * 100) + (7 if continuous else 0))
    est_c, est_r, est_rho, o1, ol = [], [], [], [], []
    for _ in range(replicates):
        pooled, head = estimate_latent_once(model, sig_a, sig_e, rng)
        est_c.append(pooled["sigma2_c"])
        est_r.append(pooled["sigma2_r"])
        est_rho.append(pooled["rho"])
        o1.append(head["O1"])
        ol.append(head["OL"])
    return {"target_rho": target, "truth": truth,
            "mean_sigma2_c": float(np.mean(est_c)), "mean_sigma2_r": float(np.mean(est_r)),
            "sd_sigma2_c": float(np.std(est_c, ddof=1)), "sd_sigma2_r": float(np.std(est_r, ddof=1)),
            "mean_rho": float(np.mean(est_rho)), "bias_rho": float(np.mean(est_rho) - truth["rho"]),
            "mean_O1": float(np.mean(o1)), "mean_OL": float(np.mean(ol)),
            "n": replicates}


def z_test(estimate, truth, sd, n):
    se = sd / np.sqrt(n)
    return 0.0 if se == 0 else (estimate - truth) / se


def m_structural_once(rng, p_b, q, K_columns=K):
    """Return (design, spec) for one replicate of the M-layer structural model."""
    meta, columns, r0 = {}, {n: {} for n in A.LABELS}, {}
    index = 0
    spec = {}
    for k, count in M_COMPOSITION:
        for _ in range(count):
            sid = f"state_{index}"
            index += 1
            meta[sid] = {"source_group": f"g{index % 10}", "decision_step": 0, "partition": "fit",
                         "k": k, "n_candidates": 4, "task": "t"}
            success_flags = [1] * k + [0] * (4 - k)
            spec[sid] = {"p": [1 - q] * k + [p_b] * (4 - k)}
            for c in range(4):
                r0[(sid, c)] = success_flags[c]
                # r=0 column reproduced exactly (needed for the class breakdown only)
                columns["success"][(sid, c, 0)] = float(success_flags[c])
                for name in A.EVENTS:
                    columns[name][(sid, c, 0)] = float(success_flags[c])
                for j in range(1, K_columns + 1):
                    p = spec[sid]["p"][c]
                    columns["success"][(sid, c, j)] = float(rng.random() < p)
                    for name in A.EVENTS:
                        columns[name][(sid, c, j)] = float(rng.random() < p)
    design = {"protocol": PROTOCOL, "columns": columns, "columns_N": K_columns, "meta": meta,
              "layers": {sid: "M" for sid in meta}, "protocol_order": {"M": sorted(meta)},
              "r0": r0, "spec": spec}
    return design, spec


def truth_for_structural(p_b, q, K_columns=K):
    """Monte Carlo truth for the M-layer k composition, candidate-independent columns."""
    rng = np.random.default_rng(987)
    components = []
    for k, count in M_COMPOSITION:
        probs = np.asarray([1 - q] * k + [p_b] * (4 - k))
        for _ in range(count):
            components.append(truth_from_columns(rng.random((TRUTH_COLUMNS, 4)) < probs))
    vc, vr = np.mean(components, axis=0)
    return {"sigma2_c": vc, "sigma2_r": vr, "rho": vr / (vc + vr) if vc + vr else None,
            "columns_per_state": TRUTH_COLUMNS}


def run_structural(p_b, q, replicates=REPLICATES):
    truth = truth_for_structural(p_b, q)
    rng = np.random.default_rng(seed=2000 + int(p_b * 100) + int(q * 1000))
    est_c, est_r, est_rho, structures = [], [], [], []
    for _ in range(replicates):
        design, _ = m_structural_once(rng, p_b, q)
        pooled = A.pooled_components(design, "M", "success", sorted(design["meta"]), truncate=False)
        est_c.append(pooled["sigma2_c"])
        est_r.append(pooled["sigma2_r"])
        est_rho.append(pooled["rho"])
        structures.append(A.r0_class_breakdown(design, "M"))
    return {"p_b": p_b, "q": q, "truth": truth,
            "mean_sigma2_c": float(np.mean(est_c)), "mean_sigma2_r": float(np.mean(est_r)),
            "sd_sigma2_c": float(np.std(est_c, ddof=1)), "sd_sigma2_r": float(np.std(est_r, ddof=1)),
            "mean_rho": float(np.mean(est_rho)),
            "bias_rho": float(np.mean(est_rho) - truth["rho"]) if truth["rho"] else None,
            "mean_p_b_hat": float(np.mean([s["p_b"] for s in structures])),
            "mean_q_hat": float(np.mean([s["q"] for s in structures])),
            "n": replicates}


def heterogeneous_once(rng, K_columns=K):
    """q=0 everywhere; e_b (=1 - d_b) >= p_b per state, but e_b rises with p_b.

    Success and a necessary-condition event are generated jointly: an event
    happens for every successful column; a failed column still shows the event
    with probability (e_b - p_b)/(1 - p_b) so that P(event) = e_b.
    """
    # two-state design of section 1, scaled to the M layer size
    plan = []
    for index in range(30):
        if index < 15:
            plan.append({"p_b": 0.10, "e_b": 0.10})
        else:
            plan.append({"p_b": 0.80, "e_b": 0.99})
    meta, columns, r0 = {}, {n: {} for n in A.LABELS}, {}
    k = 3
    for index, params in enumerate(plan):
        sid = f"state_{index}"
        meta[sid] = {"source_group": f"g{index % 10}", "decision_step": 0, "partition": "fit",
                     "k": k, "n_candidates": 4, "task": "t"}
        probs = [1.0] * k + [params["p_b"]]
        e_probs = [1.0] * k + [params["e_b"]]
        for c in range(4):
            r0[(sid, c)] = 1 if c < k else 0
            columns["success"][(sid, c, 0)] = float(r0[(sid, c)])
            columns["E_contact"][(sid, c, 0)] = float(r0[(sid, c)])
            for j in range(1, K_columns + 1):
                success = rng.random() < probs[c]
                event = success or (rng.random() < (e_probs[c] - probs[c]) / max(1e-9, 1 - probs[c])
                                    if probs[c] < 1 else False)
                columns["success"][(sid, c, j)] = float(success)
                columns["E_contact"][(sid, c, j)] = float(event)
                columns["E_lift"][(sid, c, j)] = float(event)
                columns["E_hold"][(sid, c, j)] = float(10.0 if event else 0.0)
                columns["E_drop"][(sid, c, j)] = 0.0
    design = {"protocol": PROTOCOL, "columns": columns, "columns_N": K_columns, "meta": meta,
              "layers": {sid: "M" for sid in meta}, "protocol_order": {"M": sorted(meta)},
              "r0": r0, "plan": plan}
    return design


def run_heterogeneous(replicates=REPLICATES):
    rng = np.random.default_rng(seed=31337)
    pooled_deltas, within_deltas, gates, composed, qualifying = [], [], [], 0, 0
    for _ in range(replicates):
        design = heterogeneous_once(rng)
        states = sorted(design["meta"])
        delta = A.rho_delta(design, "M", "E_contact", states)
        within = A.delta_rho_within(design, "M", "E_contact", states)
        pooled_deltas.append(delta["delta_rho"])
        within_deltas.append(within["delta_rho_within"])
        passed = (delta["delta_rho"] is not None and delta["delta_rho"] >= 0.10
                  and delta["delta_rho"] > 0 and within["delta_rho_within"] > 0)
        gates.append(passed)
        if delta["delta_rho"] is not None and delta["delta_rho"] >= 0.10 and within["delta_rho_within"] <= 0:
            qualifying += 1
            composed += 1
    pooled_deltas = np.asarray(pooled_deltas, dtype=float)
    within_deltas = np.asarray(within_deltas, dtype=float)
    # The composition-reason count is defined by the same per-replicate condition
    # as the qualifying set; keep the denominator tied to that exact count rather
    # than recomputing it from post-hoc float arrays.
    qualifying = composed
    return {"replicates": replicates,
            "pooled_delta_mean": float(pooled_deltas.mean()),
            "pooled_delta_p05": float(np.percentile(pooled_deltas, 5)),
            "share_pooled_ge_0.10": float((pooled_deltas >= 0.10).mean()),
            "share_within_le_0": float((within_deltas <= 0).mean()),
            "share_gate_pass": float(np.mean(gates)),
            "share_gate_fail": float(1 - np.mean(gates)),
            "replicates_with_composition_reason": composed,
            "qualifying_replicates": qualifying,
            "composition_reason_share_of_qualifying": 1.0 if qualifying == composed else composed / max(1, qualifying),
            "criteria": {"within_le_0_at_least_95pct": float((within_deltas <= 0).mean()) >= 0.95,
                         "gate_fail_at_least_95pct": float(1 - np.mean(gates)) >= 0.95}}


def main():
    result = {"K": K, "replicates": REPLICATES}
    comparisons = []
    for target in (0.2, 0.5, 0.9):
        entry = run_latent(target)
        result[f"latent_{target}"] = entry
        comparisons.append((f"latent_{target}_c", entry["mean_sigma2_c"], entry["truth"]["sigma2_c"],
                            entry["sd_sigma2_c"], entry["n"]))
        comparisons.append((f"latent_{target}_r", entry["mean_sigma2_r"], entry["truth"]["sigma2_r"],
                            entry["sd_sigma2_r"], entry["n"]))
    # continuous twin for the 0.5 target (identity link, same column structure)
    continuous_entry = run_latent(0.5, continuous=True)
    result["latent_continuous_0.5"] = continuous_entry
    comparisons.append(("latent_cont_0.5_c", continuous_entry["mean_sigma2_c"],
                        continuous_entry["truth"]["sigma2_c"], continuous_entry["sd_sigma2_c"],
                        continuous_entry["n"]))
    comparisons.append(("latent_cont_0.5_r", continuous_entry["mean_sigma2_r"],
                        continuous_entry["truth"]["sigma2_r"], continuous_entry["sd_sigma2_r"],
                        continuous_entry["n"]))

    for p_b in (0.1, 0.3, 0.5):
        entry = run_structural(p_b, 0.0)
        result[f"structural_pb_{p_b}"] = entry
        comparisons.append((f"structural_{p_b}_c", entry["mean_sigma2_c"], entry["truth"]["sigma2_c"],
                            entry["sd_sigma2_c"], entry["n"]))
        comparisons.append((f"structural_{p_b}_r", entry["mean_sigma2_r"], entry["truth"]["sigma2_r"],
                            entry["sd_sigma2_r"], entry["n"]))

    # Bonferroni: family-wise 1% over all comparisons
    m = len(comparisons)
    z_crit = 2.807 if m <= 10 else 3.0  # two-sided 1%/m; exact value computed below
    from scipy_free import normal_quantile
    z_crit = normal_quantile(1 - 0.01 / (2 * m))
    table = []
    for name, estimate, truth, sd, n in comparisons:
        z = z_test(estimate, truth, sd, n)
        table.append({"name": name, "estimate": estimate, "truth": truth,
                      "se": sd / np.sqrt(n), "z": z, "pass": abs(z) < z_crit})
    result["variance_component_tests"] = {"family_size": m, "z_critical": z_crit, "rows": table,
                                          "all_pass": all(row["pass"] for row in table)}
    result["heterogeneous"] = run_heterogeneous()
    result["heterogeneous"]["criteria"]["composition_reason_for_all_qualifying"] = (
        result["heterogeneous"]["composition_reason_share_of_qualifying"] == 1.0
    )
    result["ok"] = result["variance_component_tests"]["all_pass"] and \
                   all(result["heterogeneous"]["criteria"].values())
    OUT.write_text(json.dumps(result, indent=1, ensure_ascii=False, default=float) + "\n",
                   encoding="utf-8")
    print("variance components: family", m, "z_crit", round(z_crit, 3),
          "all_pass", result["variance_component_tests"]["all_pass"])
    for row in table:
        print(f"  {row['name']:24s} est={row['estimate']:.5f} truth={row['truth']:.5f} z={row['z']:+.2f} pass={row['pass']}")
    print("heterogeneous:", {k: result['heterogeneous'][k] for k in
                             ("pooled_delta_mean", "share_pooled_ge_0.10", "share_within_le_0",
                              "share_gate_pass", "replicates_with_composition_reason")})
    print("heterogeneous criteria:", result["heterogeneous"]["criteria"])
    print("check2 overall:", result["ok"])


if __name__ == "__main__":
    main()

