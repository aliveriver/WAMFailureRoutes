"""Section 9 estimator checks 1 and 4: flow check plus pairing / boundary check.

Check 1: feed r=0 outcomes plus synthetic "fake" r>=1 columns, run every
estimator, confirm all tables and bootstrap intervals produce without error.
Check 4: build a small sample containing states whose branch start already
satisfies E_lift, and confirm that after exclusion rho_success is recomputed on
the SAME remaining subset; also check onset_step starts at 1, in_block cuts at
16, the sigma2_c truncation and "no variation" boundaries, and the Holm p rule.

Run:  python outputs/headroom_event_chain_20261123/stage1/checks_flow_pairing.py
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "stage0/events"))
import analysis as A  # noqa: E402

OUT = Path(__file__).resolve().parent / "estimator_checks.json"
PROTOCOL = json.loads((Path(__file__).resolve().parent / "protocol.json").read_text(encoding="utf-8"))
EVENTS_CSV = Path(__file__).resolve().parents[1] / "stage0/events/events_r0.csv"
CANDIDATES = (Path("/home/Data3/duankaidi/WAMFailureRoutes/libero_spatial_action_consequence_20261116"
                   "/revision_20261118/delivery_20261119/final_audit/candidates.json"))
START_FLAGS = Path(__file__).resolve().parents[1] / "stage0/events/events_r0.csv"


def build_design(k, columns_n=8, rng=None):
    """Design from real r=0 labels plus synthetic r>=1 columns (check 1)."""
    import csv
    rng = rng or np.random.default_rng(196)
    rows = list(csv.DictReader(START_FLAGS.open(encoding="utf-8")))
    with (CANDIDATES).open(encoding="utf-8") as handle:
        index = {row["candidate_id"]: row for row in json.load(handle)}
    meta, layers, start = {}, {}, {}
    columns = {name: {} for name in A.LABELS}
    r0 = {}
    by_state = {}
    for row in rows:
        by_state.setdefault(row["state_id"], []).append(row)
    for state_id, state_rows in by_state.items():
        state_rows.sort(key=lambda r: int(r["slot"]))
        k = sum(1 for r in state_rows if index[r["candidate_id"]]["success"])
        layers[state_id] = "F" if k == 0 else ("S" if k == len(state_rows) else "M")
        meta[state_id] = {"source_group": state_rows[0]["source_group"],
                          "decision_step": int(state_rows[0]["decision_step"]),
                          "partition": state_rows[0]["partition"], "k": k,
                          "n_candidates": len(state_rows), "task": state_rows[0]["task"]}
        start[state_id] = {"start_contact": state_rows[0]["start_contact"] == "1",
                           "start_lifted": state_rows[0]["start_lifted"] == "1"}
        for c, row in enumerate(state_rows):
            r0[(state_id, c)] = 1 if index[row["candidate_id"]]["success"] else 0
            columns["success"][(state_id, c, 0)] = r0[(state_id, c)]
            for name in A.EVENTS:
                columns[name][(state_id, c, 0)] = float(row[name])
            for j in range(1, columns_n + 1):
                prob = 0.15 + 0.7 * rng.random()
                columns["success"][(state_id, c, j)] = float(rng.random() < prob)
                for name in A.EVENTS:
                    base = float(row[name])
                    columns[name][(state_id, c, j)] = float(rng.random() < min(0.98, max(0.02, base)))
    return {"protocol": PROTOCOL, "columns": columns, "layers": layers, "meta": meta,
            "columns_N": columns_n, "r0": r0, "start": start}


def check_flow():
    design = build_design(196)
    report = {"design": {"states": len(design["meta"]), "columns": design["columns_N"]}}
    layer = "M"
    states = A.order_states(design, layer)
    report["M_states"] = len(states)
    head = A.pooled_headroom(design, layer, states)
    report["headroom"] = {k: v for k, v in head.items() if k != "per_state"}
    report["rho_success"] = A.rho_delta(design, layer, "success", states)
    for name in A.EVENTS:
        report["rho_" + name] = A.rho_delta(design, layer, name, states)
        report["delta_w_" + name] = A.delta_rho_within(design, layer, name, states)
    report["r0_breakdown"] = A.r0_class_breakdown(design, layer, states)
    report["rank_success"] = A.pooled_rank_correlation(design, layer, "success", states)
    for name in A.EVENTS:
        report["rank_" + name] = A.pooled_rank_correlation(design, layer, name, states)
    report["split_half"] = A.split_half(design, layer, states)
    report["budget_curve"] = {a: A.pooled_budget(design, layer, a, states) for a in (1, 2, 4, 7)}

    # bootstrap on two comparisons and one paired difference
    comparisons = [("success", lambda s: A.pooled_components(design, layer, "success", s)["rho"]),
                   ("E_contact", lambda s: A.pooled_components(design, layer, "E_contact", s)["rho"])]
    boot = A.bootstrap_compare(design, layer, comparisons, n=120, seed=7)
    report["bootstrap_smoke"] = boot
    report["ok"] = True
    return report, design


def check_pairing():
    """Check 4 with a hand-built design that has start_lifted states."""
    # 6 states, 4 candidates, K=6 columns.  Two states are "start_lifted".
    rng = np.random.default_rng(11)
    meta, layers, columns, r0, start = {}, {}, {n: {} for n in A.LABELS}, {}, {}
    for s in range(6):
        sid = f"state_p{s}"
        layers[sid] = "M"
        lifted = s < 2
        meta[sid] = {"source_group": f"g{s % 3}", "decision_step": 16, "partition": "fit",
                     "k": 3, "n_candidates": 4, "task": "t"}
        start[sid] = {"start_contact": False, "start_lifted": lifted}
        pattern = [1, 1, 1, 0]
        for c in range(4):
            r0[(sid, c)] = pattern[c]
            columns["success"][(sid, c, 0)] = pattern[c]
            for j in range(1, 7):
                p = 0.9 if c < 3 else 0.2
                columns["success"][(sid, c, j)] = float(rng.random() < p)
            for name in A.EVENTS:
                columns[name][(sid, c, 0)] = 1.0 if c < 3 else 0.0
                for j in range(1, 7):
                    columns[name][(sid, c, j)] = 1.0
    design = {"protocol": PROTOCOL, "columns": columns, "layers": layers, "meta": meta,
              "columns_N": 6, "r0": r0, "start": start,
              "protocol_order": {layer_name: sorted(meta) for layer_name in ("M", "F", "S")}}
    states = sorted(meta)
    kept = [s for s in states if not start[s]["start_lifted"]]
    full = A.pooled_components(design, "M", "success", states)
    paired = A.rho_delta(design, "M", "E_lift", kept)
    unpaired_success = full["rho"]
    checks = {
        "states_total": len(states),
        "states_after_exclusion": len(kept),
        "excluded": len(states) - len(kept),
        "success_rho_full": unpaired_success,
        "success_rho_on_kept_subset": paired["success_rho"],
        "event_rho": paired["rho"],
        "delta_rho": paired["delta_rho"],
        "uses_same_subset": abs(paired["success_rho"] - A.pooled_components(design, "M", "success", kept)["rho"]) < 1e-12,
    }

    # onset / in_block boundaries
    from events import Thresholds, compute, Trace
    frames = np.zeros((21, 2), dtype=bool)
    frames[3:9, :] = True          # contact frames 3..8  -> onset 3, in_block 1
    pose = np.linspace(0.90, 0.98, 21)
    command = np.ones(20)
    trace = Trace(contacts=frames, pose_z=pose, command=command,
                  extra={"decision_step": 16, "steps": 20, "termination": "horizon",
                         "metadata": {"decision_step": 16}})
    record = compute(trace, 0.90, Thresholds())
    checks["onset_step"] = record["E_contact_onset"]
    checks["onset_is_first_true_frame_index"] = record["E_contact_onset"] == 3
    checks["in_block_true"] = record["in_block_E_contact"] == 1

    frames2 = np.zeros((21, 2), dtype=bool)
    frames2[18:21, :] = True
    trace2 = Trace(contacts=frames2, pose_z=pose, command=command,
                   extra={"decision_step": 16, "steps": 20, "termination": "horizon",
                          "metadata": {"decision_step": 16}})
    record2 = compute(trace2, 0.90, Thresholds())
    checks["late_onset"] = record2["E_contact_onset"]
    checks["in_block_false_after_16"] = record2["in_block_E_contact"] == 0

    # sigma2_c truncation and no-variation boundaries
    flat = np.ones((4, 6))
    comp = A.state_components(flat)
    checks["flat_state"] = {"sigma2_c": comp["sigma2_c"], "sigma2_r": comp["sigma2_r"],
                            "no_variation": comp["var_total"] == 0}
    design_flat = {"protocol": PROTOCOL, "layers": {"state_x": "M"},
                   "meta": {"state_x": {"source_group": "g", "decision_step": 0, "partition": "fit",
                                        "k": 4, "n_candidates": 4, "task": "t"}},
                   "columns_N": 6, "r0": {(("state_x"), c): 1 for c in range(4)},
                   "columns": {n: {(("state_x"), c, j): 1.0 for c in range(4) for j in range(7)}
                               for n in A.LABELS}}
    pooled = A.pooled_components(design_flat, "M", "success", ["state_x"])
    checks["no_variation_pooled"] = {"rho": pooled["rho"], "no_variation": pooled["no_variation"]}
    checks["truncation_rule_ok"] = pooled["rho"] is None and pooled["no_variation"]

    # Holm p rule
    order = ["a", "b", "c", "d"]
    alphas = A.holm(order)
    checks["holm_alphas"] = alphas
    checks["holm_first_is_0.0125"] = abs(alphas["a"] - 0.0125) < 1e-12
    checks["holm_last_is_0.05"] = abs(alphas["d"] - 0.05) < 1e-12
    checks["ok"] = (checks["uses_same_subset"] and checks["onset_is_first_true_frame_index"]
                    and checks["in_block_true"] and checks["in_block_false_after_16"]
                    and checks["truncation_rule_ok"] and checks["holm_first_is_0.0125"])
    return checks


def main():
    flow, _ = check_flow()
    pairing = check_pairing()
    result = {"check1_flow": flow, "check4_pairing_boundaries": pairing,
              "check1_pass": flow["ok"], "check4_pass": pairing["ok"]}
    OUT.write_text(json.dumps(result, indent=1, ensure_ascii=False, default=float) + "\n",
                   encoding="utf-8")
    print("check1 (flow):", flow["ok"])
    print("  M headroom:", {k: flow["headroom"][k] for k in ("O1", "Oin", "OL", "RL")})
    print("  rho_success:", flow["rho_success"]["rho"])
    print("  bootstrap keys:", sorted(flow["bootstrap_smoke"]))
    print("check4 (pairing/boundaries):", pairing["ok"])
    for key in ("states_total", "states_after_exclusion", "success_rho_full",
                "success_rho_on_kept_subset", "uses_same_subset", "onset_step",
                "in_block_true", "in_block_false_after_16", "holm_alphas"):
        print(f"  {key}: {pairing[key]}")


if __name__ == "__main__":
    main()
