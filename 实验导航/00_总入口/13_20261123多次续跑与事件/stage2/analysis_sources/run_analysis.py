"""Stage-1 results producer: build the design from recorded r>=1 runs and emit
every table the goal requires.

  python run_analysis.py --root ROOT --protocol stage1/protocol.json \
      --manifest stage0/candidates.json --out stage1/results.json

The design is assembled from
  ROOT/runs/<state_id>/r<r>/<candidate_key>_rep<r>.hdf5
Each file is read with the frozen event extractor (stage0/events/events.py).
Success is `terminal_success` from the file metadata, cross-checked against
`truth/success.any()`; a mismatch aborts.
"""
import argparse
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import h5py
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[0] / "stage0/events"))
import analysis as A  # noqa: E402
import events as EV  # noqa: E402
from validate_stage1_complete import check_exploration_output, require_grid


def read_run(path, z_initial):
    trace = EV.load_trace(path)
    meta = trace.extra["metadata"]
    with h5py.File(path, "r") as handle:
        success = bool(handle["truth/success"][:].any())
    if success != bool(meta["terminal_success"]):
        raise ValueError(f"{path}: metadata/array success mismatch")
    record = EV.compute(trace, z_initial)
    return meta, success, record


def attach_inblock(design, events_csv):
    """Attach the block-internal event columns from events_r0.csv (identical in every column)."""
    import csv
    rows = list(csv.DictReader(events_csv.open(encoding="utf-8")))
    index = {}
    for row in json.loads(Path(MANIFEST_PATH[0]).read_text()):
        index[row["candidate_id"]] = (row["state_id"], row["slot"])
    for label in A.EVENTS:
        column = "in_block_" + label
        design[column] = {}
    for row in rows:
        key = index.get(row["candidate_id"])
        if key is None or key[0] not in design["meta"]:
            continue
        for label in A.EVENTS:
            design["in_block_" + label][key] = float(row["in_block_" + label])
    return design


MANIFEST_PATH = [None]


def build(root, protocol, manifest_path, heights_path, max_column=None, candidate_count=4):
    """Load every run into a design.

    max_column truncates to the first N columns, which is how a partially written tree
    looked at an earlier moment.  Tests use it to pin the columns_N rule; the analysis
    itself always takes the full tree.
    """
    MANIFEST_PATH[0] = manifest_path
    index = json.loads(Path(manifest_path).read_text())
    heights = json.loads(Path(heights_path).read_text())["heights"]
    runs_root = root / "runs"
    if not runs_root.is_dir():
        raise FileNotFoundError(runs_root)
    runs = sorted(runs_root.rglob("*.hdf5"))
    if not runs:
        raise ValueError(f"no HDF5 runs: {runs_root}")
    columns = {name: {} for name in A.LABELS}
    meta_by_state = {}
    r0 = {}
    seen = {}
    skipped = []
    for path in runs:
        if path.name.endswith(".partial.hdf5"):
            raise ValueError(f"partial run: {path}")
        try:
            with h5py.File(path, "r") as handle:
                meta = json.loads(handle.attrs["metadata"])
            state_id, slot, rep = meta["state_id"], meta["candidate_slot"], meta["repetition"]
            if (not isinstance(state_id, str) or type(slot) is not int or type(rep) is not int
                    or slot not in range(candidate_count) or rep < 1
                    or path.parent.name != f"r{rep}" or path.parent.parent.name != state_id):
                raise ValueError(f"invalid state/slot/repetition {(state_id, slot, rep)!r}")
            z0 = heights[meta["source_group"]]
            _, success, record = read_run(path, z0)
        except (OSError, KeyError, TypeError, ValueError, IndexError) as error:
            raise ValueError(f"failed to parse run {path}: {error!r}") from error
        key_success = (state_id, slot, rep)
        if key_success in seen:
            raise ValueError(f"duplicate run {key_success}: {seen[key_success]}, {path}")
        seen[key_success] = path
        columns["success"][key_success] = float(success)
        for name in A.EVENTS:
            value = record[name]
            columns[name][key_success] = float(value) if name != "E_hold" else float(record["E_hold"])
        meta_by_state[state_id] = {"source_group": meta["source_group"],
                                   "decision_step": meta["decision_step"],
                                   "partition": meta["partition"],
                                   "task": meta["task"],
                                   "n_candidates": candidate_count,
                                   "k": None}
        r0[(state_id, slot)] = None
    # fill k and r0 labels from the frozen index
    r0_map = {}
    for row in index:
        if row["state_id"] in meta_by_state:
            key = (row["state_id"], row["slot"])
            if key in r0_map:
                raise ValueError(f"duplicate native r0 key {key}: {manifest_path}")
            r0_map[key] = 1 if row["success"] else 0
    for state_id, meta in meta_by_state.items():
        missing = [(state_id, slot) for slot in range(candidate_count) if (state_id, slot) not in r0_map]
        if missing:
            raise ValueError(f"missing native r0 keys {missing}: {manifest_path}")
        meta["k"] = sum(r0_map[state_id, slot] for slot in range(candidate_count))
    layers = {s: ("F" if m["k"] == 0 else ("S" if m["k"] == candidate_count else "M"))
              for s, m in meta_by_state.items()}
    # start markers, needed by the paired exclusion rule (section 5.2)
    import csv
    start = {}
    flags_path = Path(heights_path).parent / "events_r0.csv"
    with flags_path.open(encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            sid = row["state_id"]
            flags = {"start_contact": row["start_contact"] == "1", "start_lifted": row["start_lifted"] == "1"}
            if sid in start and start[sid] != flags:
                raise ValueError(f"inconsistent native start flags for {sid}: {flags_path}")
            start[sid] = flags
    for state_id in meta_by_state:
        if state_id not in start:
            raise ValueError(f"missing native start flags for {state_id}: {flags_path}")
        meta_by_state[state_id].update(start[state_id])
    if max_column is not None:
        columns = {label: {k: v for k, v in table.items() if k[2] <= max_column}
                   for label, table in columns.items()}
    repeats = sorted({int(p.parent.name[1:]) for p in runs
                      if max_column is None or int(p.parent.name[1:]) <= max_column})
    # columns_N must be the largest column present for EVERY state, not the largest index
    # seen anywhere.  While columns are still being written, max(repeats) names a column
    # only a handful of states have; state_matrix then finds a gap in every state, nothing
    # is complete, and every estimate collapses to 0 or None with no error at all.  That
    # is what happened once r=6 had 13 runs of 280: columns_N came out 6, all 70 states
    # were incomplete, and O1/OL/rho came back empty for M, F and S alike.
    #
    # Using the largest FULLY POPULATED index keeps the analysis on the balanced subset and
    # lets it grow as columns fill.  The states_used / states_expected accounting then
    # reports how many states that subset held.
    per_state_columns = {state_id: {rep for rep in repeats if all(
        (state_id, slot, rep) in columns["success"] for slot in range(candidate_count))}
        for state_id in meta_by_state}
    common = set.intersection(*per_state_columns.values())
    columns_n = next((rep - 1 for rep in range(1, max(repeats) + 2) if rep not in common))
    if columns_n < 2:
        raise ValueError(f"no shared consecutive analyzable columns: {runs_root}")
    design = {"protocol": protocol, "columns": columns, "layers": layers,
              "meta": meta_by_state, "columns_N": columns_n,
              "r0": r0_map, "repeats_present": repeats, "root": str(root),
              "start": start}
    return design, {"runs": len(runs), "skipped": skipped,
                    "repeats": repeats, "states": len(meta_by_state),
                    "columns_used": columns_n, "columns_seen": max(repeats) if repeats else 0,
                    "states_missing_used_column": sum(
                        1 for cols in per_state_columns.values() if columns_n not in cols)}


def overlap_weights(design, manifest_path=None):
    """Section 5.1 weights: w_s = (N_h/562)/n_h, the frame share of each state.

    N_h is the FULL layer size in the 562-state frame, not the number of states
    that happen to have runs on disk: absorbing N_h from the design would make the
    weights depend on collection progress and silently reweight the overall
    estimate as runs land.  The frame sizes therefore come from the frozen index.
    """
    frame_counts = {"M": 0, "F": 0, "S": 0}
    path = manifest_path or MANIFEST_PATH[0]
    index = json.loads(Path(path).read_text())
    by_state = defaultdict(list)
    for row in index:
        by_state[row["state_id"]].append(row)
    for state_id, rows in by_state.items():
        k = sum(1 for r in rows if r["success"])
        n_c = len(rows)
        layer = "S" if k == n_c else ("F" if k == 0 else "M")
        frame_counts[layer] += 1
    frame = sum(frame_counts.values())
    weights = {}
    counts = {}
    for layer in ("M", "F", "S"):
        states = [s for s in A.order_states(design, layer) if s in design["meta"]]
        counts[layer] = {"N_h": frame_counts[layer], "n_h": len(states),
                         "frame_share": frame_counts[layer] / frame if frame else None}
        if not states:
            continue
        per_state = (frame_counts[layer] / frame) / len(states) if frame else 0.0
        for state_id in states:
            weights[state_id] = per_state
    return weights, frame_counts, counts


def R_state_budget(design, layer, state_id, a):
    """Per-state budget point: gain and oracle when selecting on `a` columns."""
    matrix = A.state_matrix(design, layer, "success", state_id)
    if matrix is None:
        return None
    gain = A.budget_gain(matrix, a)
    oracle = A.budget_oracle(matrix, a) if hasattr(A, "budget_oracle") else None
    if gain is None:
        return None
    return {"gain": gain, "oracle": oracle if oracle is not None else gain}


def overall_table(design):
    """Frame-weighted overall estimate across M/F/S (section 5.1, section 5.3).

    Reported separately from the per-layer tables because the overall rho is
    dominated by the S layer (weight 501/562) and must never be read as the
    M-layer result or fed into the third-branch judgement.
    """
    weights, totals, counts = overlap_weights(design)
    states = list(weights)
    if not states:
        return {"states": 0, "weights": counts, "frame": totals}
    out = {"states": len(states), "weights": counts, "frame": totals,
           "note": ("frame-weighted across M/F/S; dominated by S (501/562). "
                    "Not the M-layer result and not used for the third branch.")}

    # headroom: accumulate per state with the frame weights
    acc = {"O1": 0.0, "Oin": 0.0, "OL": 0.0}
    used = 0
    for state_id, w in weights.items():
        layer_of = design["layers"][state_id]
        matrix = A.state_matrix(design, layer_of, "success", state_id)
        if matrix is None:
            continue
        head = A.state_headroom(matrix)
        if head is None:
            continue
        used += 1
        for key in acc:
            acc[key] += w * head[key]
    out["headroom"] = {"O1": acc["O1"], "Oin": acc["Oin"], "OL": acc["OL"],
                       "RL": (acc["OL"] / acc["O1"]) if acc["O1"] else None,
                       "states_used": used, "states_expected": len(states)}

    # budget curve: weighted mean of the per-state gains
    for a in (1, 2, design["columns_N"] // 2, design["columns_N"] - 1):
        gain = oracle = 0.0
        counted = 0
        for state_id, w in weights.items():
            layer_of = design["layers"][state_id]
            matrix = A.state_matrix(design, layer_of, "success", state_id)
            if matrix is None:
                continue
            point = A.budget_gain(matrix, a)
            if point is None:
                continue
            counted += 1
            gain += w * point
            oracle += w * (matrix.mean(axis=1).max() - matrix.mean())
        out[f"budget_a{a}"] = {"gain": gain, "states_used": counted}
        out[f"oracle_a{a}"] = {"gain": oracle}

    out["rho"] = {}
    for label in ("success",) + A.EVENTS:
        comp = A.pooled_components(design, "M", label, states, weights=weights)
        denom = comp["sigma2_c"] + comp["sigma2_r"]
        out["rho"][label] = {"rho": (comp["sigma2_r"] / denom) if denom > 0 else None,
                             "sigma2_c": comp["sigma2_c"],
                             "sigma2_r": comp["sigma2_r"],
                             "states_used": comp["states_used"]}
    return out


def development_split(design, layer="M"):
    """Section 5.1: development states take part but are reported separately."""
    states = [s for s in A.order_states(design, layer) if s in design["meta"]]
    out = {}
    for name, keep in (("development", True), ("non_development", False)):
        subset = [s for s in states
                  if (design["meta"][s]["partition"] == "development") == keep]
        if not subset:
            out[name] = {"states": 0}
            continue
        head = {k: v for k, v in A.pooled_headroom(design, layer, subset).items()
                if k != "per_state"}
        comp = A.pooled_components(design, layer, "success", subset)
        denom = comp["sigma2_c"] + comp["sigma2_r"]
        out[name] = {"states": len(subset), "headroom": head,
                     "rho_success": (comp["sigma2_r"] / denom) if denom > 0 else None}
    return out


def _drop_until_fail(design, layer, states, head, floor):
    """Smallest k such that dropping the k largest |O^L| contributors breaks the floor.

    Returns the record {drop_until_fail, top2_share, states_contributing} or None when
    there is nothing to attribute.  drop_until_fail is None if the estimate survives every
    drop.  The intent is a single readable number: how many states this pass depends on.
    """
    per_state = head.get("per_state") or {}
    values = {}
    for sid, item in per_state.items():
        v = item.get("OL") if isinstance(item, dict) else item
        if v is not None:
            values[sid] = float(v)
    if not values or head.get("OL") is None:
        return None
    ordered = sorted(values.items(), key=lambda kv: -abs(kv[1]))
    total = sum(values.values())
    denom = abs(total) if total else 1.0
    top2 = (sum(v for _, v in ordered[:2]) / denom) if len(ordered) >= 2 else (
        ordered[0][1] / denom)
    drop_k = None
    for k in range(1, len(ordered) + 1):
        drop = {sid for sid, _ in ordered[:k]}
        keep = [s for s in states if s not in drop]
        if not keep:
            break
        value = A.pooled_headroom(design, layer, keep)["OL"]
        if value is None or value < floor:
            drop_k = k
            break
    return {"drop_until_fail": drop_k, "top2_share": float(top2),
            "states_contributing": len(values), "floor": floor}


def table(design, layer, formal=False):
    states = A.order_states(design, layer)
    states = [s for s in states if s in design["meta"]]
    out = {"states": len(states)}
    head = A.pooled_headroom(design, layer, states)
    out["headroom"] = {k: v for k, v in head.items() if k != "per_state"}
    # How many of the largest contributors must go before O^L falls under G1's 0.05 floor?
    # A pooled estimate over a partially covered layer can look like a full-sample result;
    # this number is what lets the report say how few states a pass rests on.  It is a
    # description of fragility and does not feed the gate, which uses the full estimate.
    out["headroom_sensitivity"] = _drop_until_fail(design, layer, states, head, 0.05)
    for a in (1, 2, design["columns_N"] // 2, design["columns_N"] - 1):
        out[f"budget_a{a}"] = A.pooled_budget(design, layer, a, states)
        out[f"oracle_a{a}"] = A.pooled_oracle_budget(design, layer, a, states)
    out["rho"] = {}
    for label in ("success",) + A.EVENTS:
        entry = A.rho_delta(design, layer, label, states)
        within = A.delta_rho_within(design, layer, label, states)
        entry["delta_rho_within"] = within["delta_rho_within"]
        entry["within_states"] = within["states_used"]
        # ICC(1,K) = sigma2_c / (sigma2_c + sigma2_r / K): reliability of the K-column mean
        pooled = A.pooled_components(design, layer, label, states)
        denom = pooled["sigma2_c"] + pooled["sigma2_r"] / max(1, design["columns_N"])
        entry["icc"] = (pooled["sigma2_c"] / denom) if denom > 0 else None
        entry["states_used"] = pooled["states_used"]
        out["rho"][label] = entry
    # two units of analysis, both reported: cell-level (tolerates a partially written
    # grid) and grid-complete (the set pooled_components actually uses, so e_b and rho_L
    # describe the same states).  Section 5.2's pairing rule needs the second.
    if design["r0"] is not None:
        out["r0_breakdown"] = A.r0_class_breakdown(design, layer, states)
        out["r0_breakdown_paired"] = A.r0_class_breakdown(design, layer, states, require_full_grid=True)
    if formal and design["r0"] is not None:
        for key in ("r0_breakdown", "r0_breakdown_paired"):
            out[key]["success_without_event"] = {label: sum(
                bool(success) and not bool(design["columns"][label][cell])
                for cell, success in design["columns"]["success"].items() if cell[0] in states)
                for label in ("E_contact", "E_lift")}
    # Section 5.2 fixes the scoring direction per event: L1/L2/L3 higher is better,
    # L4 (E_drop) LOWER is better.  delta_selection already flipped E_drop but the
    # rank tables did not, so E_drop's rank correlation carried the wrong sign and its
    # "is the event better at choosing" comparison was inverted.
    def _direction(label):
        return -1 if label == "E_drop" else 1

    out["rank"] = {label: A.pooled_rank_correlation(design, layer, label, states,
                                                    direction=_direction(label))
                   for label in ("success",) + A.EVENTS}
    out["rank_kendall"] = {label: A.pooled_rank_correlation(design, layer, label, states,
                                                            direction=_direction(label))["tau_b"]
                           for label in ("success",) + A.EVENTS}
    out["delta_selection"] = {
        label: A.delta_selection(design, layer, label, states, direction=_direction(label))
        for label in A.EVENTS}
    out["split_half"] = A.split_half(design, layer, states)
    if not formal:
        out["rank_intervals"] = rank_intervals(design, layer, states)
    # sensitivity: what rho_rank would be if undifferentiated states were kept and scored
    # 0 instead of dropped.  Section 5.3's literal reading drops them, but the two give
    # different answers (in the pilot, opposite signs for E_hold), so both are reported.
    out["rank_drop_bias"] = rank_drop_bias(design, layer, states)
    # the oriented score direction per event, so the report can say that E_drop is
    # flipped rather than letting a negative difference read as worse ordering
    out["rank_direction"] = {label: _direction(label) for label in A.EVENTS}
    return out


def rank_drop_bias(design, layer, states):
    """rho_rank under 'drop constant ratings' vs 'keep them and score 0'."""
    K = design["columns_N"]

    def direction(label):
        return -1 if label == "E_drop" else 1

    result = {}
    for label in ("success",) + A.EVENTS:
        sign = direction(label)
        strict = A.pooled_rank_correlation(design, layer, label, states, direction=sign)
        values = []
        for s in states:
            matrix = A.state_matrix(design, layer, label, s)
            if matrix is None:
                continue
            per_column = []
            for j in range(K):
                score = matrix[:, j] * sign
                others = [j2 for j2 in range(K) if j2 != j]
                if not others:
                    continue
                rating = np.nanmean(matrix[:, others], axis=1)
                if np.allclose(rating, rating[0]) or np.allclose(score, score[0]):
                    per_column.append(0.0)
                    continue
                r = A.spearman(score, rating)
                per_column.append(0.0 if r is None else r)
            if per_column:
                values.append(float(np.mean(per_column)))
        result[label] = {
            "strict": strict.get("rho_rank"),
            "strict_states": strict.get("states_used"),
            "including_constants": float(np.mean(values)) if values else None,
            "all_states": len(values)}
    return result


def rank_intervals(design, layer, states, n_boot=A.BOOTSTRAP_N):
    """Paired bootstrap intervals for rho_rank(event) - rho_rank(success) and Delta_sel."""
    labels = ("success",) + A.EVENTS

    def _direction(label):
        return -1 if label == "E_drop" else 1

    stats = {}
    for label in labels:
        stats["rank_" + label] = (
            lambda drawn, label=label: A.pooled_rank_correlation(
                design, layer, label, drawn, direction=_direction(label))["rho_rank"])
    for label in A.EVENTS:
        stats["sel_" + label] = (
            lambda drawn, label=label: A.delta_selection(
                design, layer, label, drawn,
                direction=_direction(label))["delta_sel"])
    series = A.horseshoe_free_bootstrap(design, layer, stats, n=n_boot)
    out = {"rank_delta": {}, "delta_sel": {}, "n_boot": n_boot}
    for label in A.EVENTS:
        out["rank_delta"][label] = A.paired_interval(series.get("rank_" + label),
                                                     series.get("rank_success"))
        selection = series["sel_" + label]
        out["delta_sel"][label] = A.paired_interval(selection, np.zeros_like(selection))
    return out


def clustered_intervals(design, layer, states, measures):
    """Bootstrap statistics computed from per-state rows over the same source draws."""
    rng = np.random.default_rng(A.BOOTSTRAP_SEED)
    draws = defaultdict(list)
    for _ in range(A.BOOTSTRAP_N):
        sample = A.stratified_bootstrap_indices(design, layer, rng, states)
        for label, statistic in measures.items():
            value = statistic(sample)
            if value is not None and np.isfinite(value):
                draws[label].append(value)
    return {label: {"lo": float(np.percentile(draws[label], 2.5)) if draws[label] else None,
                    "hi": float(np.percentile(draws[label], 97.5)) if draws[label] else None,
                    "n_valid": len(draws[label]), "n_boot": A.BOOTSTRAP_N} for label in measures}


def breakdown_intervals(design, states):
    points = A.r0_class_breakdown(design, "M", states, require_full_grid=True)
    keys = [key for key in points if key in {"q", "p_b"} or key.startswith(("e_g_", "e_b_"))]
    per_state = {state: A.r0_class_breakdown(design, "M", [state], require_full_grid=True) for state in states}

    def statistic(draw, key):
        success_class = "0" if key == "p_b" or key.startswith("e_b_") else "1"
        label = key[4:] if key.startswith(("e_g_", "e_b_")) else "success"
        weighted_sum = denom = 0
        for state in draw:
            entry = per_state[state]
            value = entry[key]
            if value is None:
                continue
            count = entry["n_columns"][success_class][label]
            weighted_sum += value * count
            denom += count
        return weighted_sum / denom if denom else None

    return clustered_intervals(design, "M", states, {
        key: (lambda draw, key=key: statistic(draw, key)) for key in keys})


def selection_intervals(design, layer, states):
    result = {}
    for label in A.EVENTS:
        scores = {state: A.delta_selection(design, layer, label, [state], direction=-1 if label == "E_drop" else 1)["delta_sel"]
                  for state in states}
        scores = {state: score for state, score in scores.items() if score is not None}
        result[label] = clustered_intervals(design, layer, list(scores), {
            "difference": lambda draw: np.mean([scores[state] for state in draw]) if draw else None,
        })["difference"]
    return result


def paired_rank_intervals(design, layer, states):
    """Source-cluster resamples of paired state-level ranking differences."""
    states = list(states)
    success = {state: A.state_rank_correlation(design, layer, "success", state) for state in states}
    output = {"n_boot": A.BOOTSTRAP_N, "seed": A.BOOTSTRAP_SEED}
    for metric_index, metric in enumerate(("spearman", "kendall")):
        by_event, series = {}, {}
        for label in A.EVENTS:
            differences = {}
            for state in states:
                reference = success[state][metric_index]
                score = A.state_rank_correlation(design, layer, label, state,
                                                 direction=-1 if label == "E_drop" else 1)[metric_index]
                if reference is not None and score is not None:
                    differences[state] = score - reference
            by_event[label] = {"states_used": len(differences), "states_expected": len(states),
                               "state_ids": list(differences),
                               "point": float(np.mean(list(differences.values()))) if differences else None}
            if not differences:
                series[label] = np.full(A.BOOTSTRAP_N, np.nan)
                continue
            rng = np.random.default_rng(A.BOOTSTRAP_SEED)
            values = [float(np.mean([differences[state] for state in
                       A.stratified_bootstrap_indices(design, layer, rng, list(differences))]))
                      for _ in range(A.BOOTSTRAP_N)]
            series[label] = np.asarray(values)
            by_event[label]["p_le_zero"] = float(np.mean(series[label] <= 0)) or 1 / (A.BOOTSTRAP_N + 1)
        ordered = sorted(series, key=lambda label: by_event[label].get("p_le_zero", 1.0))
        for label, interval in A.holm_interval(series, ordered).items():
            by_event[label]["holm_interval"] = interval
        output[metric] = by_event
    return output


def start_of(design, state_id, key):
    """Use recorded or independently constructed starting-state flags."""
    return bool(design["start"][state_id][key])


def buckets(design, layer, states, formal=False):
    """Decision-step buckets: M -> {0}, {16}, {32,48,64}; others -> 0-48, 64-112, 128-192."""
    if layer == "M":
        groups = {"ds0": [0], "ds16": [16], "ds32_64": [32, 48, 64]}
    else:
        groups = {"ds0_48": [0, 16, 32, 48], "ds64_112": [64, 80, 96, 112],
                  "ds128_192": [128, 144, 160, 176, 192]}
    out = {}
    for name, steps in groups.items():
        subset = [s for s in states if design["meta"][s]["decision_step"] in steps]
        entry = {"states": len(subset), "steps": steps}
        if formal:
            entry["labels"] = bucket_labels(design, layer, subset)
            out[name] = entry
            continue
        if not subset:
            out[name] = entry
            continue
        entry["excluded_contact"] = sum(1 for s in subset if start_of(design, s, "start_contact"))
        entry["excluded_lift"] = sum(1 for s in subset if start_of(design, s, "start_lifted"))
        def effective(state_id):
            matrix = A.state_matrix(design, layer, "success", state_id)
            if matrix is None:
                return False
            comp = A.state_components(matrix)
            return comp["MS_c"] - comp["MS_r"] > 0

        entry["effective_states_success"] = sum(1 for s in subset if effective(s))
        entry["rho"] = {}
        for label in ("success",) + A.EVENTS:
            kept = subset
            if label == "E_contact":
                kept = [s for s in subset if not start_of(design, s, "start_contact")]
            elif label == "E_lift":
                kept = [s for s in subset if not start_of(design, s, "start_lifted")]
            entry["excluded_" + label] = len(subset) - len(kept)
            if len(kept) < 2:
                entry["rho"][label] = None
                continue
            rho = A.pooled_components(design, layer, label, kept)
            entry["rho"][label] = rho["rho"]
            if label in ("E_lift", "E_drop"):
                entry["base_" + label] = float(np.mean(
                    [design["columns"][label][s, c, j] for s in kept for c in range(design["meta"][s]["n_candidates"])
                     for j in range(1, design["columns_N"] + 1)
                     if (s, c, j) in design["columns"][label]]))
        out[name] = entry
    # does any single bucket drive Delta-rho?
    if layer == "M":
        full = {}
        for label in A.EVENTS:
            delta = A.rho_delta(design, layer, label, states)["delta_rho"]
            full[label] = delta
        sensitivity = {}
        for name in groups:
            rest = [s for s in states if s not in
                    [x for x in states if design["meta"][x]["decision_step"] in groups[name]]]
            if len(rest) < 2:
                continue
            changes = {}
            for label in A.EVENTS:
                value = A.rho_delta(design, layer, label, rest)["delta_rho"]
                if value is None or full.get(label) is None:
                    continue
                sign_flip = (value > 0) != (full[label] > 0)
                changes[label] = {"delta_without": value, "sign_flip": bool(sign_flip),
                                  "abs_change": abs(value - full[label])}
            sensitivity[name] = changes
        out["_sensitivity"] = {"full": full, "leave_one_bucket_out": sensitivity,
                               "criterion": "sign flip or |change| > 0.10 on any event"}
        flagged = [name for name, changes in sensitivity.items()
                   if any(c["sign_flip"] or c["abs_change"] > 0.10 for c in changes.values())]
        out["_sensitivity"]["sensitive_to_decision_step"] = bool(flagged)
        out["_sensitivity"]["flagged_buckets"] = flagged
    return out


def bucket_labels(design, layer, states, frame_weights=None):
    kept_by_label = {}
    components = {}
    groups = defaultdict(list)
    for state in states:
        groups[design["layers"][state]].append(state)
    weights = frame_weights or dict.fromkeys(states, 1)
    out = {}
    for label in A.LABELS:
        flag = {"E_contact": "start_contact", "E_lift": "start_lifted"}.get(label)
        kept = [state for state in states if flag is None or not start_of(design, state, flag)]
        kept_by_label[label] = set(kept)
        values, joint, total = 0.0, 0.0, 0.0
        components[label] = {}
        for state in kept:
            matrix = A.state_matrix(design, design["layers"][state], label, state)
            comp = A.state_components(matrix)
            components[label][state] = ((comp["MS_c"] - comp["MS_r"]) / design["columns_N"], comp["MS_r"])
            weight = weights[state]
            values += weight * float(np.mean(matrix > 0 if label == "E_hold" else matrix))
            total += weight
            if label == "E_drop":
                lift = A.state_matrix(design, design["layers"][state], "E_lift", state)
                joint += weight * float(np.mean(matrix * lift))
        out[label] = {"states_used": len(kept), "excluded": len(states) - len(kept),
                      "effective_states": sum(candidate > 0 for candidate, _ in components[label].values()),
                      "base_rate": values / total if total else None}
        if label == "E_drop":
            out[label]["base_rate_joint_lift"] = joint / total if total else None

    def rho(label, draw):
        candidate = residual = 0.0
        for state in draw:
            if state in kept_by_label[label]:
                var_c, var_r = components[label][state]
                candidate += weights[state] * var_c
                residual += weights[state] * var_r
        candidate, residual = max(0, candidate), max(0, residual)
        return residual / (candidate + residual) if candidate + residual > 0 else None

    if frame_weights is None:
        intervals = {label: clustered_intervals(design, layer, list(components[label]), {
            "rho": lambda draw, label=label: rho(label, draw),
        })["rho"] for label in out}
    else:
        rng = np.random.default_rng(A.BOOTSTRAP_SEED)
        draws = {label: [] for label in out}
        for _ in range(A.BOOTSTRAP_N):
            sample = [state for stratum, group in groups.items()
                      for state in A.stratified_bootstrap_indices(design, stratum, rng, group)]
            for label in out:
                value = rho(label, sample)
                if value is not None:
                    draws[label].append(value)
        intervals = {label: {"lo": float(np.percentile(values, 2.5)) if values else None,
                             "hi": float(np.percentile(values, 97.5)) if values else None,
                             "n_valid": len(values), "n_boot": A.BOOTSTRAP_N} for label, values in draws.items()}
    for label in out:
        out[label].update(rho=rho(label, states), interval=intervals[label])
    return out


def overall_buckets(design):
    weights, _, _ = overlap_weights(design)
    out = {}
    for name, steps in {"ds0_48": [0, 16, 32, 48], "ds64_112": [64, 80, 96, 112],
                        "ds128_192": [128, 144, 160, 176, 192]}.items():
        states = [state for state in weights if design["meta"][state]["decision_step"] in steps]
        out[name] = {"states": len(states), "steps": steps, "labels": bucket_labels(design, "overall", states, weights)}
    return out


def inblock_validity(design, layer, states, formal=False):
    """Rank correlation of the block-internal event score with the K-column success mean."""
    out = {}
    for label in A.EVENTS:
        column = "in_block_" + label
        if column not in design:
            continue
        values = {}
        for s in states:
            scores = []
            means = []
            for c in range(design["meta"][s]["n_candidates"]):
                scores.append(design[column][(s, c)])
                row = [design["columns"]["success"][(s, c, j)] for j in range(1, design["columns_N"] + 1)
                       if (s, c, j) in design["columns"]["success"]]
                means.append(float(np.mean(row)) if row else np.nan)
            scores = np.asarray(scores, dtype=float)
            means = np.asarray(means, dtype=float)
            if np.allclose(scores, scores[0]) or np.all(np.isnan(means)):
                continue
            # same per-event direction as the whole-trajectory tables: E_drop is
            # lower-is-better, so an unflipped score would invert its correlation
            direction = -1.0 if label == "E_drop" else 1.0
            rho = A.spearman(scores * direction, means)
            if rho is None:
                continue
            values[s] = rho
        out[label] = {"rho_rank": float(np.mean(list(values.values()))) if values else None,
                      "states_used": len(values), "evaluable": len(values) >= 10}
        if formal:
            out[label]["interval"] = clustered_intervals(design, layer, list(values), {
                "rho": lambda draw: np.mean([values[state] for state in draw]) if draw else None,
            })["rho"]
    return out


def hold_zero_profile(design, layer, states, formal=False):
    """Section 5.2: report how many candidates never made contact at all.

    E_hold is a duration in frames and is 0 whenever the two fingers never closed
    on the object.  If most candidates sit at 0, the event is mostly a contact
    indicator rather than a hold-duration signal, and the report must say so
    instead of presenting its rho as if it measured duration.
    """
    table_ = design["columns"].get("E_hold", {})
    K = design["columns_N"]
    total = zero = 0
    # Section 5.2 says 'how many CANDIDATES never made contact', so count a candidate
    # as all-zero rather than counting candidate-columns: a candidate whose contact
    # happened in only one of its columns is not an all-zero candidate, and on uneven
    # K (20 states have 8 columns, 50 have 5) the two counts are not proportional.
    cand_total = cand_zero = 0
    for state_id in states:
        n_c = design["meta"][state_id]["n_candidates"]
        for c in range(n_c):
            values = []
            for j in range(1, K + 1):
                value = table_.get((state_id, c, j))
                if value is None:
                    continue
                values.append(value)
            if not values:
                continue
            total += len(values)
            zero += sum(1 for v in values if v == 0)
            cand_total += 1
            if all(v == 0 for v in values):
                cand_zero += 1
    share = (zero / total) if total else None
    cand_share = (cand_zero / cand_total) if cand_total else None
    result = {"candidate_columns": total, "zero": zero, "zero_share": share,
            "candidates": cand_total, "candidates_all_zero": cand_zero,
            "candidate_zero_share": cand_share,
            "mostly_zero": bool(cand_share is not None and cand_share > 0.5),
            "note": ("E_hold 主要由 0 构成" if (cand_share is not None and cand_share > 0.5)
                     else "E_hold 不是主要由 0 构成")}
    if formal:
        contacts = design["columns"]["E_contact"]
        never = sum(not any(contacts[state, slot, repetition] for repetition in range(1, K + 1))
                    for state in states for slot in range(design["meta"][state]["n_candidates"]))
        result.update(candidate_never_contacted=never,
                      fraction_never_contacted=never / cand_total if cand_total else None)
    return result


def permutation_reference(design, layer, states, repeats=2000):
    """Section 9 check 3 on the REAL data: permute candidate labels within each column.

    This keeps each column's marginal rate and only breaks the candidate-to-outcome
    association, so the permuted sigma2_c is the null scale against which the
    observed rho should be read.  It is reported beside the observed rho, not used
    as a gate.
    """
    rng = np.random.default_rng(A.BOOTSTRAP_SEED)
    K = design["columns_N"]
    matrices = {}
    for state_id in states:
        matrix = A.state_matrix(design, layer, "success", state_id)
        if matrix is not None:
            matrices[state_id] = matrix
    if not matrices:
        return None
    sig_c, rho = [], []
    for _ in range(repeats):
        total_c = total_r = 0.0
        for matrix in matrices.values():
            shuffled = np.empty_like(matrix)
            for j in range(K):
                order = rng.permutation(matrix.shape[0])
                shuffled[:, j] = matrix[order, j]
            comp = A.state_components(shuffled)
            total_c += (comp["MS_c"] - comp["MS_r"]) / K
            total_r += comp["MS_r"]
        total_c /= len(matrices)
        total_r /= len(matrices)
        sig_c.append(total_c)
        denom = max(0.0, total_c) + max(0.0, total_r)
        rho.append(max(0.0, total_r) / denom if denom > 0 else np.nan)
    arr = np.asarray(sig_c)
    sd = arr.std(ddof=1)
    z = 0.0 if sd == 0 else arr.mean() / (sd / np.sqrt(len(arr)))
    rho_arr = np.asarray(rho, dtype=float)
    valid = rho_arr[~np.isnan(rho_arr)]
    observed = A.pooled_components(design, layer, "success", list(matrices), truncate=False)["sigma2_c"]
    return {"states": len(matrices), "state_ids": list(matrices), "repeats": repeats,
            "sigma2_c_mean": float(arr.mean()), "sigma2_c_sd": float(sd),
            "observed_sigma2_c": observed, "z_vs_zero": float(z),
            "z_observed_vs_null": (float((observed - arr.mean()) / sd) if sd else None),
            "z_formulas": {"z_vs_zero": "mean(null)/(sd(null)/sqrt(B))",
                           "z_observed_vs_null": "(observed-mean(null))/sd(null)"},
            "pass": bool(abs(z) < 3),
            "rho_null_median": float(np.median(valid)) if len(valid) else None,
            "rho_null_lo": float(np.percentile(valid, 2.5)) if len(valid) else None,
            "rho_null_hi": float(np.percentile(valid, 97.5)) if len(valid) else None,
            "rho_null_n": int(len(valid)),
            "note": "null scale for rho; the observed rho is read against this, not gated by it"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--protocol", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--heights", required=True)
    parser.add_argument("--inblock", required=True,
                        help="events_r0.csv, for the block-internal predictive validity table")
    parser.add_argument("--out", required=True)
    parser.add_argument("--allow-partial", action="store_true")
    parser.add_argument("--candidate-count", type=int, default=4)
    args = parser.parse_args()
    root, protocol_path = Path(args.root), Path(args.protocol)
    if args.allow_partial:
        check_exploration_output(root, args.out)
    final_path = protocol_path.with_name("protocol_final.json")
    coverage = require_grid(root, protocol_path, final_path, args.allow_partial, args.candidate_count)
    protocol = json.loads(Path(args.protocol).read_text())
    design, info = build(root, protocol, args.manifest, args.heights, candidate_count=args.candidate_count)
    info.update({key: coverage[key] for key in ("final", "partial", "coverage", "layers")})
    if not args.allow_partial:
        config = json.loads(final_path.read_bytes())["configuration"]
        expected = {(state, slot, rep) for state in coverage["per_state"]
                    for slot in range(args.candidate_count) for rep in config["repetitions"]}
        actual = set(design["columns"]["success"])
        if actual != expected or design["columns_N"] != config["K"]:
            raise SystemExit(f"formal analysis grid mismatch in {root / 'runs'}: {sorted(actual ^ expected)}")
        design["strict_grid"] = True
    info["protocol_sha256"] = hashlib.sha256(Path(args.protocol).read_bytes()).hexdigest()
    attach_inblock(design, Path(args.inblock))
    result = {"info": info}
    for layer in ("M", "F", "S"):
        if any(design["layers"][s] == layer for s in design["meta"]):
            entry = table(design, layer, formal=coverage["final"])
            states = [s for s in A.order_states(design, layer) if s in design["meta"]]
            entry["buckets"] = buckets(design, layer, states, formal=coverage["final"])
            entry["inblock_validity"] = inblock_validity(design, layer, states, formal=coverage["final"])
            entry["hold_zero"] = hold_zero_profile(design, layer, states, formal=coverage["final"])
            entry["permutation_null"] = permutation_reference(design, layer, states[:10] if coverage["final"] and layer == "M" else states)
            result[layer] = entry
    # section 5.7 also mandates the frame-weighted overall estimate and the
    # development split inside M, so they are always written, even when empty
    result["overall"] = overall_table(design)
    result["overall"]["sampling_note"] = ("M/F/S are frozen sampling strata; the weighted r>=1 estimates "
                                           "are not the same measurement as the full-frame r=0 single-column gain.")
    result["M"]["development_split"] = development_split(design, "M")
    if coverage["final"]:
        mixed_states = A.order_states(design, "M")
        result["overall"]["buckets"] = overall_buckets(design)
        result["M"]["paired_rank_intervals"] = paired_rank_intervals(design, "M", mixed_states)
        result["M"]["selection_intervals"] = selection_intervals(design, "M", mixed_states)
        result["M"]["r0_breakdown_intervals"] = breakdown_intervals(design, mixed_states)
    Path(args.out).write_text(json.dumps(result, indent=1, ensure_ascii=False, default=float) + "\n",
                              encoding="utf-8")
    print(json.dumps(info, indent=1))
    for layer in ("M", "F", "S"):
        if layer in result:
            print(layer, "states", result[layer]["states"],
                  "O1", round(result[layer]["headroom"]["O1"], 4),
                  "OL", round(result[layer]["headroom"]["OL"], 4),
                  "rho_succ", result[layer]["rho"]["success"]["rho"])


if __name__ == "__main__":
    main()
