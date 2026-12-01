"""Verify the coverage figures in the incomplete v2 delivery."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    audit = json.loads((HERE / "missing_cells.json").read_text(encoding="utf-8"))
    delivery = (HERE / "交付_第1段结论_v2.md").read_text(encoding="utf-8")
    checks = {}
    for key in ("expected_cells", "unique_cells", "missing_cells"):
        checks[key] = f"| {audit[key]} | `missing_cells.json:{key}` |" in delivery
    for layer, row in audit["layers"].items():
        checks[layer] = f"| {row['complete_states']}/{row['expected_states']} | `missing_cells.json:layers.{layer}` |" in delivery
    report = {"scope": "coverage only; no complete-grid results or gate exist", "checks": checks,
              "pass": all(checks.values()), "final": False}
    (HERE / "numbers_check.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
