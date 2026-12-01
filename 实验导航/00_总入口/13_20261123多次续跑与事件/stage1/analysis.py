"""Stage-1 estimators (goal section 5.3), implemented exactly once.

Pure functions over a "design" object:

    design = {
        "protocol":   the frozen protocol.json dict,
        "columns":    {"success": {(state_id, slot, r): 0/1 or float}, "E_contact": ..., ...},
        "layers":     {"state_id": "M"|"F"|"S"},
        "meta":       {"state_id": {"source_group":..., "decision_step":..., "partition":...,
                                    "k":..., "n_candidates":..., "task":...}},
        "columns_N":  K  (number of r>=1 columns)
    }

Everything here is deterministic given the design, so the estimator checks can
compare against analytic truths.  `bootstrap` resamples source groups inside
each layer with a fixed seed.
"""
import hashlib
import math
from collections import defaultdict

import numpy as np

EVENTS = ("E_contact", "E_lift", "E_hold", "E_drop")
LABELS = ("success",) + EVENTS
ALPHA = 0.05
BOOTSTRAP_N = 2000
BOOTSTRAP_SEED = 195


# ---------------------------------------------------------------- utilities
def digest(value):
    text = __import__("json").dumps(value, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode()).hexdigest()


def state_ids(design, layer=None):
    ids = sorted(design["meta"])
    if layer is None:
        return ids
    return [s for s in ids if design["layers"][s] == layer]


def order_states(design, layer):
    """Frozen protocol order, truncated to the sampled prefix."""
    if "protocol_order" in design:
        return list(design["protocol_order"].get(layer, []))
    protocol = design["protocol"]
    n = {"M": protocol["default_sample"]["n_M"],
         "F": protocol["default_sample"]["n_F"],
         "S": protocol["default_sample"]["n_S"]}[layer]
    n = min(n, len(protocol["order"][layer]))
    return protocol["order"][layer][:n]


def state_matrix(design, layer, label, state_id, columns=None):
    """Return array (n_candidates, K) for one state, or None if a cell is missing."""
    meta = design["meta"][state_id]
    K = design["columns_N"]
    table = design["columns"][label]
    matrix = np.full((meta["n_candidates"], K), np.nan)
    for c in range(meta["n_candidates"]):
        for j in range(K):
            key = (state_id, c, j + 1)
            if key not in table:
                return None
            matrix[c, j] = table[key]
    return matrix


# ------------------------------------------------------- selection headroom
def tie_expected_choice(scores, values):
    """Expected value under uniform tie-breaking among argmax candidates."""
    scores = np.asarray(scores, dtype=float)
    values = np.asarray(values, dtype=float)
    best = scores.max()
    winners = np.isclose(scores, best)
    return float(values[winners].mean()), int(winners.sum())


def state_headroom(matrix):
    """O1, O^in, O^L for one state's (K_c, K) outcome matrix."""
    K_c, K = matrix.shape
    per_column_gain = [matrix[:, j].max() - matrix[:, j].mean() for j in range(K)]
    o1 = float(np.mean(per_column_gain))
    means = matrix.mean(axis=1)
    o_in = float(means.max() - means.mean())
    held = []
    for j in range(K):
        others = np.delete(matrix, j, axis=1).mean(axis=1)
        value, _ = tie_expected_choice(others, matrix[:, j])
        held.append(value - matrix[:, j].mean())
    return {"O1": o1, "Oin": o_in, "OL": float(np.mean(held))}


def budget_gain(matrix, a):
    """Average gain when selecting on `a` columns and scoring on the rest."""
    from itertools import combinations
    K_c, K = matrix.shape
    if a >= K:
        return None
    gains = []
    for chosen in combinations(range(K), a):
        rest = [j for j in range(K) if j not in chosen]
        scores = matrix[:, list(chosen)].mean(axis=1)
        value, _ = tie_expected_choice(scores, matrix[:, rest].mean(axis=1))
        gains.append(value - matrix[:, rest].mean())
    return float(np.mean(gains))


def pooled_budget(design, layer, a, states=None, weights=None):
    """Weighted budget curve point: select on `a` columns, score on the rest.

    Renormalised over contributing states for the same reason as pooled_headroom: the
    budget curve is read as an absolute gain level, so a short-weighted sum would
    understate every point whenever a state lacks a complete grid.
    """
    states = states if states is not None else order_states(design, layer)
    if weights is None:
        weights = {s: 1.0 / len(states) for s in states}
    total, used, weight_used = 0.0, 0, 0.0
    for s in states:
        matrix = state_matrix(design, layer, "success", s)
        if matrix is None:
            continue
        gain = budget_gain(matrix, a)
        if gain is None:
            continue
        total += weights[s] * gain
        weight_used += weights[s]
        used += 1
    if weight_used and used:
        total /= weight_used
    return {"gain": total if used else None, "states_used": used,
            "states_expected": len(states), "weight_used": weight_used}


def oracle_budget_gain(matrix, a):
    """Oracle ceiling averaged over every C(K,a) partition, mirroring budget_gain.

    The previous implementation took the FIRST a columns as the selection set and the
    trailing K-a as the scoring set -- a single partition.  budget_gain averages over all
    C(K,a) of them, so the two were different estimands, and subtracting them to get
    "available space" was subtracting unlike quantities.  The symptom was a non-monotone
    ceiling: 0.1146, 0.1313, 0.1250, 0.0938 for a = 1, 2, 3, 6, because a=1 scored on
    columns 1..6 while a=2 scored on 2..6 and the two are not comparable.

    Averaging over partitions makes the ceiling independent of a, which is what it should
    be: knowing which candidate is best does not depend on how many columns you looked at.
    Verified in check_oracle_budget.py, which recomputes both versions side by side.
    """
    from itertools import combinations
    K_c, K = matrix.shape
    if a >= K:
        return None
    gains = []
    for chosen in combinations(range(K), a):
        rest = [j for j in range(K) if j not in chosen]
        value = matrix[:, rest].mean(axis=1)
        gains.append(value.max() - value.mean())
    return float(np.mean(gains))


def pooled_oracle_budget(design, layer, a, states=None, weights=None):
    """Oracle ceiling for the same budget: best candidate known, scored on K-a columns.

    Renormalised over contributing states, matching pooled_budget -- the two are
    subtracted to give the available space, so they must share a denominator or the
    difference is meaningless.  They must also average over the same partitions, which is
    what oracle_budget_gain fixes.
    """
    states = states if states is not None else order_states(design, layer)
    if weights is None:
        weights = {s: 1.0 / len(states) for s in states}
    total, used, weight_used = 0.0, 0, 0.0
    for s in states:
        matrix = state_matrix(design, layer, "success", s)
        if matrix is None:
            continue
        gain = oracle_budget_gain(matrix, a)
        if gain is None:
            continue
        total += weights[s] * gain
        weight_used += weights[s]
        used += 1
    if weight_used and used:
        total /= weight_used
    return {"gain": total if used else None, "states_used": used,
            "states_expected": len(states), "weight_used": weight_used}


# ------------------------------------------------------ variance components
def state_components(matrix):
    """Two-way decomposition for one state.  Returns MS_c, MS_r, sigma2_c, sigma2_r."""
    K_c, K = matrix.shape
    grand = matrix.mean()
    row = matrix.mean(axis=1)
    col = matrix.mean(axis=0)
    z = matrix - grand - (row[:, None] - grand) - (col[None, :] - grand)
    ss_c = K * float(((row - grand) ** 2).sum())
    ss_r = float((z ** 2).sum())
    ms_c = ss_c / (K_c - 1)
    ms_r = ss_r / ((K_c - 1) * (K - 1))
    sigma2_c = max(0.0, (ms_c - ms_r) / K)
    sigma2_r = max(0.0, ms_r)
    return {"MS_c": ms_c, "MS_r": ms_r, "sigma2_c": sigma2_c, "sigma2_r": sigma2_r,
            "var_total": sigma2_c + sigma2_r}


def pooled_components(design, layer, label, states=None, weights=None, truncate=True):
    """Pool MS_c/MS_r across states, then truncate once (section 5.3).

    truncate=False returns the pre-truncation values, needed by estimator check 3.

    A state whose (candidate x K) grid is incomplete contributes nothing, because
    state_matrix returns None rather than guessing the missing cells.  The weights are
    therefore renormalised over the states that survive: leaving them scaled by
    1/len(states) would shrink both variance components by the fraction that dropped
    out, and because sigma2_c can be negative before truncation the two components do
    NOT shrink proportionally -- the pooled ratio would move, silently.  states_used
    and states_expected are both returned so a caller can assert on it.
    """
    states = states if states is not None else order_states(design, layer)
    K = design["columns_N"]
    kept = [s for s in states if state_matrix(design, layer, label, s) is not None]
    if not kept:
        return {"sigma2_c": 0.0, "sigma2_r": 0.0, "rho": None, "icc": None,
                "states_used": 0, "states_expected": len(states), "no_variation": True}
    if weights is None:
        weights = {s: 1.0 / len(kept) for s in kept}
    else:
        total_weight = sum(weights[s] for s in kept)
        if total_weight <= 0:
            weights = {s: 1.0 / len(kept) for s in kept}
        else:
            weights = {s: weights[s] / total_weight for s in kept}
    num_c = num_r = 0.0
    used = 0
    for s in kept:
        matrix = state_matrix(design, layer, label, s)
        comp = state_components(matrix)
        w = weights[s]
        num_c += w * (comp["MS_c"] - comp["MS_r"]) / K
        num_r += w * comp["MS_r"]
        used += 1
    sigma2_c = max(0.0, num_c) if truncate else num_c
    sigma2_r = max(0.0, num_r) if truncate else num_r
    total = sigma2_c + sigma2_r
    rho = None if total == 0 else sigma2_r / total
    icc = None if total == 0 else sigma2_c / (sigma2_c + sigma2_r / K)
    return {"sigma2_c": sigma2_c, "sigma2_r": sigma2_r, "rho": rho, "icc": icc,
            "states_used": used, "states_expected": len(states),
            "no_variation": total == 0}


def pooled_headroom(design, layer, states=None, weights=None):
    """Weighted O1 / Oin / OL over states that have a complete grid.

    State weights must be renormalised over the states that actually survive, or the
    totals shrink in proportion to the missing weight.  That matters because G1 reads
    OL's absolute value: on an uneven grid (some states still being written) a plain
    sum would report OL as if the missing states had zero gain, and G1's 0.05 floor
    would be tested against an artificially small number.  pooled_components already
    renormalises; this brings the headroom and budget functions in line.
    """
    states = states if states is not None else order_states(design, layer)
    if weights is None:
        weights = {s: 1.0 / len(states) for s in states}
    totals = {"O1": 0.0, "Oin": 0.0, "OL": 0.0}
    used = 0
    per_state = {}
    weight_used = 0.0
    for s in states:
        matrix = state_matrix(design, layer, "success", s)
        if matrix is None:
            continue
        head = state_headroom(matrix)
        per_state[s] = head
        for key in totals:
            totals[key] += weights[s] * head[key]
        weight_used += weights[s]
        used += 1
    if weight_used and used:
        for key in totals:
            totals[key] /= weight_used
    gain = totals["OL"] / totals["O1"] if totals["O1"] else None
    return {"O1": totals["O1"], "Oin": totals["Oin"], "OL": totals["OL"], "RL": gain,
            "states_used": used, "states_expected": len(states),
            "weight_used": weight_used, "per_state": per_state}


# ------------------------------------------------------------ re-draw ratio
def rho_delta(design, layer, label, states=None, paired_with_success=True):
    """rho for `label`, plus Delta-rho against success on the SAME state subset."""
    states = states if states is not None else order_states(design, layer)
    success = pooled_components(design, layer, "success", states)
    target = pooled_components(design, layer, label, states)
    delta = None
    if success["rho"] is not None and target["rho"] is not None:
        delta = success["rho"] - target["rho"]
    return {"label": label, "rho": target["rho"], "success_rho": success["rho"],
            "delta_rho": delta, "states": target["states_used"],
            "sigma2_c": target["sigma2_c"], "sigma2_r": target["sigma2_r"]}


def delta_rho_within(design, layer, label, states=None):
    """State-internal Delta-rho_w (section 5.3).

    Weight T_s = max(0, (MS_c,s - MS_r,s)/K) + MS_r,s from the SUCCESS components,
    shared by both sides.  A state only contributes when both rho values are
    defined and T_s > 0; `states_used` counts exactly those states, because the
    report says "states included" and a state dropped for having no variation was
    not included.
    """
    states = states if states is not None else order_states(design, layer)
    K = design["columns_N"]
    num = den = 0.0
    used = 0
    # `incomplete` matters: state_matrix returns None when a state lacks any cell of
    # the grid, and on uneven K (20 states have 8 columns, 50 have 5) that is the
    # common case while later columns are still being written.  Without this counter
    # a reader sees states_used=1 next to skipped=4 and cannot tell where the other 25
    # states went -- they were dropped for an incomplete grid, not for having no
    # variation.  Section 5.3 makes the included-state count load-bearing (precondition
    # (a) is >= 10 states), so the accounting has to add up.
    skipped = {"no_variation": 0, "zero_weight": 0, "incomplete_grid": 0}
    for s in states:
        m_succ = state_matrix(design, layer, "success", s)
        m_lab = state_matrix(design, layer, label, s)
        if m_succ is None or m_lab is None:
            skipped["incomplete_grid"] += 1
            continue
        c_succ = state_components(m_succ)
        c_lab = state_components(m_lab)
        t_s = max(0.0, (c_succ["MS_c"] - c_succ["MS_r"]) / K) + c_succ["MS_r"]
        if t_s <= 0:
            skipped["zero_weight"] += 1
            continue
        if c_succ["var_total"] == 0 or c_lab["var_total"] == 0:
            skipped["no_variation"] += 1
            continue
        rho_s = c_succ["sigma2_r"] / c_succ["var_total"]
        rho_l = c_lab["sigma2_r"] / c_lab["var_total"]
        num += t_s * (rho_s - rho_l)
        den += t_s
        used += 1
    return {"delta_rho_within": (num / den) if den else None, "states_used": used,
            "states_skipped": skipped}


# ------------------------------------------------------- r=0 class breakdown
def r0_class_breakdown(design, layer, states=None, require_full_grid=False):
    """q_hat, p_b_hat and per-event rates for the r=0 success/failure classes.

    `require_full_grid` exists because this function and pooled_components count in
    different units.  Here the unit is the candidate-column cell, so a state missing its
    6th, 7th and 8th columns still contributes its first five.  pooled_components needs
    a complete state grid and skips such a state entirely.  On uneven K -- 20 states
    with 8 columns, 50 with 5 -- the two therefore cover different state sets, and
    putting e_b next to rho_L as though they described the same states would be wrong.

    With require_full_grid=True only states with every cell of every label present are
    used, which is exactly the set pooled_components keeps, so the paired comparison in
    section 5.2 is available.  Both versions are reported.
    """
    states = states if states is not None else order_states(design, layer)
    K = design["columns_N"]
    if require_full_grid:
        states = [s for s in states
                  if all(state_matrix(design, layer, label, s) is not None
                         for label in ("success",) + EVENTS)]
    buckets = {1: {"success": [], **{name: [] for name in EVENTS}},
               0: {"success": [], **{name: [] for name in EVENTS}}}
    for s in states:
        for c in range(design["meta"][s]["n_candidates"]):
            cls = int(design["r0"][(s, c)])
            for label in ("success",) + EVENTS:
                table = design["columns"][label]
                for j in range(1, K + 1):
                    if (s, c, j) in table:
                        buckets[cls][label].append(table[(s, c, j)])
    def mean(values):
        return float(np.mean(values)) if values else None
    out = {"n_columns": {str(k): {name: len(v) for name, v in b.items()} for k, b in buckets.items()},
           "states_used": len(states), "require_full_grid": bool(require_full_grid)}
    out["p_b"] = mean(buckets[0]["success"])
    out["q"] = None if out["p_b"] is None or mean(buckets[1]["success"]) is None else \
        1 - mean(buckets[1]["success"])
    out["success_g"] = mean(buckets[1]["success"])
    out["success_b"] = mean(buckets[0]["success"])
    for name in EVENTS:
        out["e_g_" + name] = mean(buckets[1][name])
        out["e_b_" + name] = mean(buckets[0][name])
    # "event absent but successful" candidate-columns (necessity check)
    out["success_without_event"] = {}
    for name in ("E_contact", "E_lift"):
        table_s, table_e = design["columns"]["success"], design["columns"][name]
        count = sum(1 for key, value in table_s.items()
                    if value and key in table_e and not table_e[key])
        out["success_without_event"][name] = count
    return out


# --------------------------------------------------- within-state rank correlation
def _rank(values):
    values = np.asarray(values, dtype=float)
    order = values.argsort()
    ranks = np.empty(len(values), dtype=float)
    sorted_values = values[order]
    i = 0
    while i < len(values):
        j = i
        while j + 1 < len(values) and np.isclose(sorted_values[j + 1], sorted_values[i]):
            j += 1
        ranks[order[i:j + 1]] = 0.5 * (i + j) + 1
        i = j + 1
    return ranks


def spearman(x, y):
    rx, ry = _rank(x), _rank(y)
    if rx.std() == 0 or ry.std() == 0:
        return None
    return float(np.corrcoef(rx, ry)[0, 1])


def kendall_tau_b(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    n = len(x)
    concordant = discordant = tie_x = tie_y = 0
    for i in range(n):
        for j in range(i + 1, n):
            dx = x[i] - x[j]
            dy = y[i] - y[j]
            if dx == 0 and dy == 0:
                tie_x += 1
                tie_y += 1
            elif dx == 0:
                tie_x += 1
            elif dy == 0:
                tie_y += 1
            elif dx * dy > 0:
                concordant += 1
            else:
                discordant += 1
    denom = math.sqrt((concordant + discordant + tie_x) * (concordant + discordant + tie_y))
    return None if denom == 0 else (concordant - discordant) / denom


def state_rank_correlation(design, layer, label, state_id, direction=1):
    """Mean over scoring columns of Spearman(score_j, mean success on other columns)."""
    matrix = state_matrix(design, layer, "success", state_id)
    score_matrix = state_matrix(design, layer, label, state_id) if label != "success" else matrix
    if matrix is None or score_matrix is None:
        return None, None
    K = matrix.shape[1]
    rhos, taus = [], []
    for j in range(K):
        scores = score_matrix[:, j] * direction
        if np.allclose(scores, scores[0]):
            continue
        others = np.delete(matrix, j, axis=1).mean(axis=1)
        if np.allclose(others, others[0]):
            continue
        rho = spearman(scores, others)
        tau = kendall_tau_b(scores, others)
        if rho is not None:
            rhos.append(rho)
        if tau is not None:
            taus.append(tau)
    if not rhos:
        return None, None
    return float(np.mean(rhos)), float(np.mean(taus)) if taus else None


def pooled_rank_correlation(design, layer, label, states=None, direction=1):
    states = states if states is not None else order_states(design, layer)
    values, taus, used = [], [], 0
    for s in states:
        rho, tau = state_rank_correlation(design, layer, label, s, direction)
        if rho is None:
            continue
        values.append(rho)
        if tau is not None:
            taus.append(tau)
        used += 1
    return {"rho_rank": float(np.mean(values)) if values else None,
            "tau_b": float(np.mean(taus)) if taus else None, "states_used": used}


# -------------------------------------------------------------- split-half
def split_half(design, layer, states=None):
    """Split-half reliability of the K-column mean, with the Spearman-Brown correction.

    Section 5.3 asks for C(K, K/2)/2 partitions, i.e. each unordered split once.
    Requiring column 0 to sit in the first half does that exactly: every unordered
    split has exactly one orientation containing column 0.  (An earlier version
    had the condition inverted and dropped every split containing column 0, which
    kept only half the partitions and, at K=8, rejected whole states.)
    """
    from itertools import combinations
    states = states if states is not None else order_states(design, layer)
    K = design["columns_N"]
    correlations, used, partitions = [], 0, 0
    for s in states:
        matrix = state_matrix(design, layer, "success", s)
        if matrix is None:
            continue
        pairs = []
        for chosen in combinations(range(K), K // 2):
            if 0 not in chosen:            # keep one orientation per unordered split
                continue
            partitions += 1
            rest = [j for j in range(K) if j not in chosen]
            a, b = matrix[:, list(chosen)].mean(axis=1), matrix[:, list(rest)].mean(axis=1)
            if np.allclose(a, a[0]) or np.allclose(b, b[0]):
                continue
            rho = spearman(a, b)
            if rho is not None:
                pairs.append(rho)
        if pairs:
            correlations.append(np.mean(pairs))
            used += 1
    r = float(np.mean(correlations)) if correlations else None
    # 'partitions' accumulates over states that HAD a usable matrix, while 'used' counts only
    # the states that then survived the all-constant check.  Dividing one by the other does
    # not give partitions per state -- it inflates with every dropped state (at K=6 it
    # reported 20 where the true count is 10).  Report both numbers instead of a ratio that
    # answers a different question.
    return {"r": r, "spearman_brown": (2 * r / (1 + r)) if r is not None and r > -1 else None,
            "states_used": used,
            "partitions_enumerated": partitions,
            "partitions_per_used_state": (partitions / used) if used else None,
            "partitions_per_state_theory": len([c for c in __import__("itertools").combinations(
                range(K), K // 2) if 0 in c])}


# ------------------------------------------------------- delta selection (a=1)
def delta_selection(design, layer, label, states=None, direction=1):
    """Delta_sel: gain(select on 1 column of the event) - gain(select on 1 column of success).

    Both select on the SAME column and are scored on the other K-1 (section 5.3).
    Also returns the headroom that was available to any selector at a=1, so a
    wide interval is not read as 'the event is useless'.
    """
    states = states if states is not None else order_states(design, layer)
    K = design["columns_N"]
    success_gain, event_gain, oracle_gain = [], [], []
    used = 0
    for s in states:
        matrix = state_matrix(design, layer, "success", s)
        scores = state_matrix(design, layer, label, s) if label != "success" else matrix
        if matrix is None or scores is None:
            continue
        used += 1
        for j in range(K):
            rest = [q for q in range(K) if q != j]
            rating = matrix[:, rest].mean(axis=1)
            base = rating.mean()
            s_value, _ = tie_expected_choice(matrix[:, j], rating)
            success_gain.append(s_value - base)
            e_value, _ = tie_expected_choice(scores[:, j] * direction, rating)
            event_gain.append(e_value - base)
            oracle_gain.append(rating.max() - base)
    if not used:
        return {"delta_sel": None, "gain_success": None, "gain_event": None,
                "available_space": None, "states_used": 0}
    gs = float(np.mean(success_gain))
    ge = float(np.mean(event_gain))
    go = float(np.mean(oracle_gain))
    return {"delta_sel": ge - gs, "gain_success": gs, "gain_event": ge,
            "available_space": go - gs, "oracle_a1": go, "states_used": used}


def horseshoe_free_bootstrap(design, layer, statistics, n=None, seed=None):
    """Paired stratified bootstrap for arbitrary per-state statistics.

    `statistics` maps a name to a function(states) -> float | None.  All names are
    evaluated on the SAME resamples, so the differences between them carry the
    correct covariance (section 5.3 requires this for Delta-rho and rho_rank).
    """
    n = n or BOOTSTRAP_N
    seed = BOOTSTRAP_SEED if seed is None else seed
    rng = np.random.default_rng(seed)
    draws = defaultdict(list)
    for _ in range(n):
        drawn = stratified_bootstrap_indices(design, layer, rng)
        values = {}
        for name, fn in statistics.items():
            try:
                values[name] = fn(drawn)
            except Exception:                                  # noqa: BLE001
                values[name] = None
        for name, value in values.items():
            draws[name].append(np.nan if value is None else value)
    return {name: np.asarray(series, dtype=float) for name, series in draws.items()}


def paired_interval(series_a, series_b):
    """Percentile interval of a - b, computed on the same resamples."""
    a = np.asarray(series_a, dtype=float)
    b = np.asarray(series_b, dtype=float)
    diff = a - b
    valid = diff[~np.isnan(diff)]
    total = len(diff)
    if len(valid) < 10:
        # Say so explicitly rather than returning nothing: a missing interval is a
        # fact about the data (too few resamples where both statistics exist),
        # not something to hide.
        return {"delta": None, "lo": None, "hi": None,
                "p_le_zero": None, "n": int(len(valid)), "n_total": int(total),
                "insufficient": True}
    return {"delta": float(np.median(valid)),
            "lo": float(np.percentile(valid, 2.5)),
            "hi": float(np.percentile(valid, 97.5)),
            "p_le_zero": float((valid <= 0).mean()),
            "n": int(len(valid)), "n_total": int(total), "insufficient": False}


# ------------------------------------------------------------- bootstrap
def stratified_bootstrap_indices(design, layer, rng, states=None):
    """Resample source groups inside a layer; return the drawn state ids."""
    universe = states if states is not None else order_states(design, layer)
    universe = [s for s in universe if s in design["meta"]]
    groups = defaultdict(list)
    for s in universe:
        groups[design["meta"][s]["source_group"]].append(s)
    keys = sorted(groups)
    if not keys:
        return []
    chosen = rng.choice(len(keys), size=len(keys), replace=True)
    drawn = []
    for index in chosen:
        drawn.extend(groups[keys[index]])
    return drawn


def bootstrap_compare(design, layer, comparisons, n=None, seed=None):
    """Paired bootstrap of several statistics on the same resamples.

    comparisons: list of (name, callable(states) -> float or None)
    Returns percentile intervals for each statistic and for every pairwise difference.
    """
    n = n or BOOTSTRAP_N
    seed = BOOTSTRAP_SEED if seed is None else seed
    rng = np.random.default_rng(seed)
    draws = defaultdict(list)
    for _ in range(n):
        states = stratified_bootstrap_indices(design, layer, rng)
        values = {}
        for name, fn in comparisons:
            try:
                values[name] = fn(states)
            except Exception:
                values[name] = None
        for name, value in values.items():
            draws[name].append(np.nan if value is None else value)
        names = [c[0] for c in comparisons]
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                a, b = values[names[i]], values[names[j]]
                if a is None or b is None:
                    draws[f"{names[i]}-{names[j]}"].append(np.nan)
                else:
                    draws[f"{names[i]}-{names[j]}"].append(a - b)
    out = {}
    for name, series in draws.items():
        arr = np.asarray(series, dtype=float)
        valid = arr[~np.isnan(arr)]
        out[name] = {"mean": float(valid.mean()) if len(valid) else None,
                     "lo": float(np.percentile(valid, 2.5)) if len(valid) else None,
                     "hi": float(np.percentile(valid, 97.5)) if len(valid) else None,
                     "n_valid": int(len(valid)),
                     "p_le_zero": float((valid <= 0).mean()) if len(valid) else None}
    return out


def holm(order, alpha=ALPHA):
    """Holm-adjusted per-test alpha, in the given order (smallest p first)."""
    m = len(order)
    return {name: alpha / (m - i) for i, name in enumerate(order)}


def holm_interval(series_lo_hi, ordered_names, alpha=ALPHA):
    """Holm intervals from stored bootstrap difference series."""
    m = len(ordered_names)
    out = {}
    for i, name in enumerate(ordered_names):
        a_i = alpha / (m - i)
        series = np.asarray(series_lo_hi[name], dtype=float)
        valid = series[~np.isnan(series)]
        if not len(valid):
            out[name] = {"lo": None, "hi": None, "alpha": a_i}
            continue
        out[name] = {"lo": float(np.percentile(valid, 100 * a_i / 2)),
                     "hi": float(np.percentile(valid, 100 * (1 - a_i / 2))),
                     "alpha": a_i}
    return out
