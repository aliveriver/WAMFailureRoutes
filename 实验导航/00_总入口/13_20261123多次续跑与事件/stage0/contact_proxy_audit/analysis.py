import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

OUT = Path(__file__).parent
RESULT = json.loads((OUT / "server_result.json").read_text(encoding="utf-8-sig"))
INDEX = Path(r"outputs/libero_spatial_action_consequence_20261116/revision_20261118/delivery_20261119/final_audit/candidates.json")


def write_csv(name, rows):
    rows = list(rows)
    fields = sorted({key for row in rows for key in row})
    with (OUT / name).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def strata(pair):
    if pair["state_id"] == "state_77e17c0bab74b37cb0b802f7af24572d":
        return "all_success_counterexample"
    return "development_directional_review" if pair["partition"] == "development" else "non_development_discovery"


def category(pair):
    c, t, p = pair["contact_divergence"], pair["physical_divergence"], pair["proxy_divergence"]
    if c and p and not t:
        return "contact_and_proxy_only"
    if c and not p and not t:
        return "contact_only"
    if t and not c and not p:
        return "target_or_comprehensive_only"
    if p and not c and not t:
        return "proxy_only"
    if t and p and not c:
        return "target_comprehensive_and_proxy_only"
    if c and t and p:
        return "contact_target_comprehensive_and_proxy"
    if t and not c and p:
        return "target_comprehensive_and_proxy_only"
    return "none"


def aggregate(rows):
    result = {}
    for key in sorted({strata(r) for r in rows}):
        subset = [r for r in rows if strata(r) == key]
        result[key] = {
            "pair_count": len(subset),
            "category_counts": dict(Counter(category(r) for r in subset)),
            "contact_divergence": sum(r["contact_divergence"] for r in subset),
            "target_or_comprehensive_divergence": sum(r["physical_divergence"] for r in subset),
            "proxy_divergence": sum(r["proxy_divergence"] for r in subset),
            "physical_block_confirmed": sum(r["within_first_16"] for r in subset),
            "physical_boundary": sum(r["physical_phase"] == "boundary" for r in subset),
            "physical_continuation": sum(r["physical_phase"] == "continuation" for r in subset),
            "cannot_compare_after": sum(r["cannot_compare_after"] for r in subset),
            "states": len({r["state_id"] for r in subset}),
            "sources": sorted({r["source_group"] for r in subset}),
            "tasks": sorted({r["task"] for r in subset}),
        }
        state_rates = []
        for state in sorted({r["state_id"] for r in subset}):
            sr = [r for r in subset if r["state_id"] == state]
            state_rates.append({"state_id": state, "pair_count": len(sr), "physical_rate": sum(r["physical_divergence"] for r in sr) / len(sr), "proxy_rate": sum(r["proxy_divergence"] for r in sr) / len(sr), "block_rate": sum(r["within_first_16"] for r in sr) / len(sr)})
        result[key]["state_equal_mean"] = {name: sum(x[name] for x in state_rates) / len(state_rates) for name in ("physical_rate", "proxy_rate", "block_rate")}
        result[key]["state_rates"] = state_rates
    return result


def c_proxy_bucket(row):
    c, t, p = row["contact_divergence"], row["physical_divergence"], row["proxy_divergence"]
    if c and p:
        return "contact_and_proxy"
    if c and not t and not p:
        return "contact_only"
    if not c and t and not p:
        return "target_or_comprehensive_only"
    if not c and not t and p:
        return "proxy_only"
    if not c and not t and not p:
        return "none"
    return "other_overlap"


manifest = list(csv.DictReader((Path(r"outputs/carry_event_server_readonly_20261120T2137Z/candidate_manifest.csv")).open(encoding="utf-8")))
write_csv("anonymous_candidate_manifest.csv", manifest)
write_csv("event_annotations_blinded.csv", RESULT["events"])
write_csv("pair_metrics_blinded.csv", RESULT["pairs"])
(OUT / "blind_hash.txt").write_text(RESULT["blind_hash"] + "\n", encoding="utf-8")

index = {row["candidate_id"]: row for row in json.loads(INDEX.read_text(encoding="utf-8"))}
outcomes = {row["candidate_id"]: bool(row["success"]) for row in index.values()}
event_by_id = {row["candidate_anon_id"]: row for row in RESULT["events"]}
revealed = []
for pair in RESULT["pairs"]:
    a, b = outcomes[pair["candidate_a"]], outcomes[pair["candidate_b"]]
    row = dict(pair)
    row.update({"outcome_a": a, "outcome_b": b, "pair_type": "mixed_outcome" if a != b else "same_outcome_control", "stratum": strata(pair), "category": category(pair), "counterexample": pair["state_id"] == "state_77e17c0bab74b37cb0b802f7af24572d"})
    if a != b and pair["proxy_divergence"]:
        status_a = event_by_id[pair["candidate_a"]]["proxy_status"]
        status_b = event_by_id[pair["candidate_b"]]["proxy_status"]
        favorable = {"proxy_established_and_maintained"}
        if (status_a in favorable) != (status_b in favorable):
            favored = "a" if status_a in favorable else "b"
            row["proxy_success_direction"] = f"{favored}_success" if ((favored == "a") == a) else f"{favored}_failure"
            row["proxy_direction_matches_success"] = ((favored == "a") == a)
        else:
            row["proxy_success_direction"] = "not_unique"
            row["proxy_direction_matches_success"] = None
    else:
        row["proxy_success_direction"] = "not_applicable"
        row["proxy_direction_matches_success"] = None
    revealed.append(row)
write_csv("revealed_pair_analysis.csv", revealed)

main = [r for r in revealed if r["stratum"] == "non_development_discovery"]
dev = [r for r in revealed if r["stratum"] == "development_directional_review"]
counter = [r for r in revealed if r["stratum"] == "all_success_counterexample"]
mixed = [r for r in main if r["pair_type"] == "mixed_outcome"]
same = [r for r in main if r["pair_type"] == "same_outcome_control"]
direction = [r for r in mixed if r["proxy_divergence"]]
success_proxy = sum((r["outcome_a"] and r["proxy_success_direction"] == "a_success") or (r["outcome_b"] and r["proxy_success_direction"] == "b_success") for r in direction)
summary = {"blind": {"candidate_count": 124, "pair_count": 186, "blind_hash": RESULT["blind_hash"], "outcomes_read_after_blind_seal": True}, "strata": aggregate(revealed), "primary_comparison": {"mixed_outcome_pairs": len(mixed), "same_outcome_pairs": len(same), "mixed_contact_divergence": sum(r["contact_divergence"] for r in mixed), "same_contact_divergence": sum(r["contact_divergence"] for r in same), "mixed_physical_divergence": sum(r["physical_divergence"] for r in mixed), "same_physical_divergence": sum(r["physical_divergence"] for r in same), "mixed_proxy_divergence": sum(r["proxy_divergence"] for r in mixed), "same_proxy_divergence": sum(r["proxy_divergence"] for r in same), "mixed_block_physical": sum(r["within_first_16"] for r in mixed), "same_block_physical": sum(r["within_first_16"] for r in same), "mixed_proxy_direction_matches_success": success_proxy, "mixed_proxy_direction_denominator": len(direction)}, "examples": {"mixed": next((r for r in mixed if r["physical_divergence"]), None), "same_outcome": next((r for r in same if r["physical_divergence"]), None)}, "counterexample": {"pair_count": len(counter), "physical_divergence": sum(r["physical_divergence"] for r in counter), "proxy_divergence": sum(r["proxy_divergence"] for r in counter), "block_physical": sum(r["within_first_16"] for r in counter)}, "limitations": ["Pairs are clustered within 31 states and are not independent experiments.", "The 23-state discovery set was selected for mixed outcomes and is not representative of all 562 states.", "robot0_eef_pos is recorded grip_site position; the proxy is not verified grasp/carry truth.", "No model prediction or execution benefit was tested."]}
summary["c_vs_physical_vs_proxy_table"] = {group: {bucket: sum(c_proxy_bucket(r) == bucket for r in rows) for bucket in ("contact_only", "target_or_comprehensive_only", "proxy_only", "contact_and_proxy", "none", "other_overlap")} for group, rows in (("mixed_outcome", mixed), ("same_outcome_control", same))}
(OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
