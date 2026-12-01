"""Compare the historical snapshot, exploratory replay, and complete grid."""
import argparse
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
EVENTS = ("E_contact", "E_lift", "E_hold", "E_drop")


def read(path):
    return json.loads(path.read_bytes())


def write(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def comparison_rows(old, new, plan, inventory, resource):
    old_result, old_gate = old
    result, gate = new
    yield "覆盖", [plan["layers"], inventory["layers"]]
    yield "G1 点估计、区间和通过", [old_gate["G1"], gate["G1"]]
    yield "G1 最大两个贡献者占比", [data["M"]["headroom_sensitivity"]["top2_share"] for data in (old_result, result)]
    yield "M 成功 ρ", [data["rho_success_M"] for data in (old_gate, gate)]
    yield "G2", [{**old_gate["G2"], "pass": None, "tested": False}, gate["G2"]]
    keys = ("grid_states", "states_used", "effective_states", "base_rate", "rho", "delta_rho", "delta_rho_within",
            "included", "not_included_reason", "holm_stepdown", "reason")
    for event in EVENTS:
        entries = [{key: data["events"][event].get(key) for key in keys} for data in (old_gate, gate)]
        entries[0]["grid_states"] = None
        entries[0]["states_used"] = old_result["M"]["rho"][event].get("states_used")
        entries[0]["not_included_reason"] = entries[0]["reason"]["primary"]
        entries[1]["state_ids_source"] = f"gate.json:events.{event}.state_ids"
        yield event, entries
    yield "M 置换", [{**old_result["M"]["permutation_null"], "z_observed_vs_null": None},
                   result["M"]["permutation_null"]]
    for layer in "MFS":
        yield f"{layer} 分桶有效状态数", [{name: ({label: item["effective_states"] for label, item in row["labels"].items()}
                if "labels" in row else {"success": row.get("effective_states_success", 0)})
                for name, row in data[layer]["buckets"].items() if not name.startswith("_")}
                for data in (old_result, result)]
        yield f"{layer} O¹ / O^L", [[data[layer]["headroom"][key] for key in ("O1", "OL")]
                for data in (old_result, result)]
    yield "M q̂ / p̂_b / ê_g / ê_b（共同完整网格）", [{key: value for key, value in data["M"]["r0_breakdown_paired"].items()
            if key in {"q", "p_b", "states_used"} or key.startswith(("e_g_", "e_b_"))} for data in (old_result, result)]
    yield "第三解释分支", [data["third_branch"] for data in (old_gate, gate)]
    yield "第 2 段触发", [None, gate["stage2_trigger"]]
    yield "资源", [{"HDF5": plan["unique_cells"], "directory_bytes": resource["history"]["pre_repair_stage1"]["directory_bytes"]},
                  {"HDF5": inventory["unique_cells"], **resource["repair"]}]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--final", action="store_true")
    args = parser.parse_args()
    snapshot = HERE / "superseded_20261124"
    exploration = HERE / "repair_evidence/exploration"
    audit = read(HERE / "missing_cells.json")
    coverage = ", ".join(f"{layer} {row['complete_states']}/{row['expected_states']}"
                         for layer, row in audit["layers"].items())
    comparisons = {}
    for filename in ("results.json", "gate.json"):
        old_bytes = (snapshot / filename).read_bytes()
        new_bytes = (exploration / filename).read_bytes()
        old, new = json.loads(old_bytes), json.loads(new_bytes)
        comparisons[filename] = {
            "byte_equal": old_bytes == new_bytes,
            "old_sha256": hashlib.sha256(old_bytes).hexdigest(),
            "new_sha256": hashlib.sha256(new_bytes).hexdigest(),
            "changed_top_level_keys": sorted(key for key in old.keys() | new.keys()
                                             if old.get(key) != new.get(key) or (key in old) != (key in new)),
        }
        if filename == "gate.json":
            comparisons[filename]["same_G1"] = old["G1"] == new["G1"]
            comparisons[filename]["same_rho_success_M"] = old["rho_success_M"] == new["rho_success_M"]
            comparisons[filename]["event_changes"] = {
                label: {field: {"old": entry.get(field), "exploration": new["events"][label].get(field)}
                        for field in ("grid_states", "states_used", "base_rate", "effective_states", "rho", "included")}
                for label, entry in old["events"].items()
            }
    write(exploration / "snapshot_comparison.json", comparisons)
    gate = comparisons["gate.json"]
    explanation = (
        "在同一份缺格数据上，独立探索目录复算结果见 `repair_evidence/exploration/`。"
        f"G1 点估计及区间一致：{gate['same_G1']}；M 层成功重抽率一致：{gate['same_rho_success_M']}。"
        "整个输出不逐字节相同：覆盖标记、事件完整网格数、基率和未检验字段等已修正；"
        "详见 `repair_evidence/exploration/snapshot_comparison.json`。\n"
    )
    if args.final:
        old = tuple(read(snapshot / name) for name in ("results.json", "gate.json"))
        new = tuple(read(HERE / name) for name in ("results.json", "gate.json"))
        inventory = read(HERE / "repair_complete_grid.json")
        resource = read(HERE.parent / "RESOURCE_LEDGER.json")
        if not all((new[0]["info"]["final"], new[1]["final"], inventory.get("final"))):
            raise SystemExit("B requires a formally accepted complete grid")
        rows = list(comparison_rows(old, new, audit, inventory, resource))
        write(HERE / "repair_comparison.json", {"A_final": False, "B_final": True, "rows": dict(rows)})
        lines = ["# 第 1 段 A/B 重判", "", f"A 为历史缺格快照（`final=false`），覆盖 {coverage}。"
                 "B 为完整冻结网格。A 的事件网格字段曾误计，表中用空值标出，历史原值留在快照。"
                 "A 未保存观测对置换零分布的 z。", "", "| 指标 | A（历史） | B（完整） |", "|---|---|---|"]
        for label, (left, right) in rows:
            lines.append(f"| {label} | `{json.dumps(left, ensure_ascii=False)}` | `{json.dumps(right, ensure_ascii=False)}` |")
        lines.extend(["", "置换使用 `z_vs_zero = mean(null)/(sd(null)/sqrt(B))` 和 "
                      "`z_observed_vs_null = (observed-mean(null))/sd(null)`。", "", explanation])
    else:
        lines = ["# 第 1 段 A/B 重判待完整网格", "", f"A 为历史缺格快照（`final=false`），覆盖 {coverage}。"
                 "B 需等待完整冻结网格验收。", "", explanation]
    (HERE / "repair_comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
