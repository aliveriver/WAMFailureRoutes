"""Compare the historical and recomputed partial outputs without adjudicating B."""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    snapshot = HERE / "superseded_20261124"
    exploration = HERE / "repair_evidence/exploration"
    audit = json.loads((HERE / "missing_cells.json").read_bytes())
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
    (exploration / "snapshot_comparison.json").write_text(json.dumps(comparisons, indent=2) + "\n", encoding="utf-8")
    gate = comparisons["gate.json"]
    (HERE / "repair_comparison.md").write_text(
        "# 第 1 段 A/B 重判尚不可做\n\n"
        f"A 为历史快照（`final=false`），覆盖 {coverage}（`missing_cells.json:layers`）。"
        "B 需要完整冻结网格；截至本次交付，未启动补跑，B 不存在。\n\n"
        "在同一份缺格数据上，独立探索目录复算结果见 `repair_evidence/exploration/`。"
        f"G1 点估计及区间一致：{gate['same_G1']}；M 层成功重抽率一致：{gate['same_rho_success_M']}。"
        "整个输出不逐字节相同：覆盖标记、事件完整网格数、基率和未检验字段等已修正；"
        "详见 `repair_evidence/exploration/snapshot_comparison.json`。这些不是 B 的估计，不能用于触发后续段。\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
