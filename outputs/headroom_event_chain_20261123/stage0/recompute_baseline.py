"""Recompute the section 2.1 baseline numbers from candidates.json.

Every number printed here is written to baseline.json next to this script.
Run:  .venv/Scripts/python.exe stage0/recompute_baseline.py
"""
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]          # repo root
CANDIDATES = (ROOT / "outputs/libero_spatial_action_consequence_20261116/"
              "revision_20261118/delivery_20261119/final_audit/candidates.json")
OUT = Path(__file__).resolve().parent / "baseline.json"


def k_of_state(rows):
    return sum(1 for row in rows if row["success"])


def main():
    candidates = json.loads(CANDIDATES.read_text(encoding="utf-8"))
    result = {"source_file": str(CANDIDATES), "n_candidates": len(candidates)}

    by_state = defaultdict(list)
    for row in candidates:
        by_state[row["state_id"]].append(row)
    states = {sid: rows for sid, rows in by_state.items()}
    result["n_states"] = len(states)
    result["n_success"] = sum(1 for row in candidates if row["success"])
    result["n_failure"] = result["n_candidates"] - result["n_success"]

    # candidate counts per state must be four
    sizes = Counter(len(rows) for rows in states.values())
    result["candidates_per_state"] = dict(sizes)

    k_all = Counter(k_of_state(rows) for rows in states.values())
    result["k_distribution_all"] = {str(k): k_all[k] for k in sorted(k_all)}

    dev_states = {sid: rows for sid, rows in states.items()
                  if rows[0]["partition"] == "development"}
    k_dev = Counter(k_of_state(rows) for rows in dev_states.values())
    result["n_development_states"] = len(dev_states)
    result["k_distribution_development"] = {str(k): k_dev[k] for k in sorted(k_dev)}
    result["development_sources"] = len({rows[0]["source_group"] for rows in dev_states.values()})

    # state-equal random choice vs post-hoc oracle (single column r=0)
    random_rate = statistics.mean(
        sum(1 for row in rows if row["success"]) / len(rows) for rows in states.values())
    oracle_rate = statistics.mean(
        1.0 if any(row["success"] for row in rows) else 0.0 for rows in states.values())
    result["state_equal_random_success"] = random_rate
    result["state_equal_oracle_success"] = oracle_rate
    result["single_column_gain"] = oracle_rate - random_rate

    dev_random = statistics.mean(
        sum(1 for row in rows if row["success"]) / len(rows) for rows in dev_states.values())
    dev_oracle = statistics.mean(
        1.0 if any(row["success"] for row in rows) else 0.0 for rows in dev_states.values())
    result["development_random_success"] = dev_random
    result["development_oracle_success"] = dev_oracle
    result["development_single_column_gain"] = dev_oracle - dev_random

    mixed = {sid: rows for sid, rows in states.items() if 0 < k_of_state(rows) < len(rows)}
    mixed_o1 = statistics.mean(
        (max(1 if row["success"] else 0 for row in rows)
         - sum(1 for row in rows if row["success"]) / len(rows))
        for rows in mixed.values())
    result["n_mixed_states"] = len(mixed)
    result["mixed_single_column_o1_mean"] = mixed_o1
    result["mixed_o1_weighted_into_all_states"] = mixed_o1 * len(mixed) / len(states)

    mixed_dev = {sid: rows for sid, rows in mixed.items() if rows[0]["partition"] == "development"}
    mixed_nondev = {sid: rows for sid, rows in mixed.items() if rows[0]["partition"] != "development"}
    result["n_mixed_development"] = len(mixed_dev)
    result["k_distribution_mixed_development"] = dict(
        sorted(Counter(k_of_state(rows) for rows in mixed_dev.values()).items()))
    result["development_mixed_sources"] = len({rows[0]["source_group"] for rows in mixed_dev.values()})
    result["n_mixed_nondevelopment"] = len(mixed_nondev)
    result["mixed_nondevelopment_sources"] = len({rows[0]["source_group"] for rows in mixed_nondev.values()})
    result["k_distribution_mixed_nondevelopment"] = dict(
        sorted(Counter(k_of_state(rows) for rows in mixed_nondev.values()).items()))

    result["mixed_decision_step_counts"] = dict(sorted(
        Counter(rows[0]["decision_step"] for rows in mixed.values()).items()))
    result["all_decision_step_counts"] = dict(sorted(
        Counter(next(iter(rows))["decision_step"] for rows in states.values()).items()))

    # decision-step distribution by k layer
    layer_steps = defaultdict(Counter)
    for rows in states.values():
        k = k_of_state(rows)
        layer = "M" if 0 < k < len(rows) else ("F" if k == 0 else "S")
        layer_steps[layer][rows[0]["decision_step"]] += 1
    result["decision_step_by_layer"] = {layer: dict(sorted(counter.items()))
                                        for layer, counter in layer_steps.items()}

    result["partition_state_counts"] = dict(sorted(
        Counter(rows[0]["partition"] for rows in states.values()).items()))
    result["task_count"] = len({row["task"] for row in candidates})

    # --- prediction grid for rho_success and necessary-condition event rho_L ---
    # M-layer composition: 24 states with k=3, 3 with k=2, 3 with k=1 (K_c=4 always).
    k_composition = {3: 24, 2: 3, 1: 3}

    def components(ps):
        mean = sum(ps) / len(ps)
        var_c = sum((p - mean) ** 2 for p in ps) / (len(ps) - 1)
        var_r = sum(p * (1 - p) for p in ps) / len(ps)
        return var_c, var_r

    grid = []
    for p_b in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]:
        for q in [0.0, 0.05, 0.10]:
            good = 1 - q
            sum_c = sum_r = 0.0
            event_c = event_r = 0.0
            for k, count in k_composition.items():
                ps = [good] * k + [p_b] * (4 - k)
                var_c, var_r = components(ps)
                sum_c += count * var_c
                sum_r += count * var_r
                # most favourable necessary-condition event: e_g = 1, e_b = p_b
                es = [1.0] * k + [p_b] * (4 - k)
                ev_c, ev_r = components(es)
                event_c += count * ev_c
                event_r += count * ev_r
            rho_success = sum_r / (sum_c + sum_r)
            rho_event = event_r / (event_c + event_r)
            grid.append({"p_b": p_b, "q": q, "rho_success_pred": rho_success,
                         "rho_event_pred": rho_event,
                         "delta_rho_upper_pred": rho_success - rho_event})
    result["prediction_grid"] = grid
    result["prediction_grid_note"] = (
        "Equal-weight M layer with 24 k=3 / 3 k=2 / 3 k=1 states, K_c=4. sigma_c^2 is the "
        "sample variance of the four candidate rates (divide by K_c-1); sigma_r^2 is "
        "mean_c p_c(1-p_c). Components are pooled across states before taking the ratio. "
        "Same-column positive correlation shrinks sigma_r^2, so the tabulated rho_success is "
        "an upper bound for p_b, not a point prediction (section 1, point 2).")

    OUT.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "prediction_grid"},
                     indent=2, ensure_ascii=False))
    print("grid rows", len(grid), "->", OUT)


if __name__ == "__main__":
    main()
