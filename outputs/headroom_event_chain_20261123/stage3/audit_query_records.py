"""Section 7.1 prerequisite: do the stored frozen-model query records already
contain imagined futures, latents, or native values?

Scans every `model_queries.jsonl` under the project root and reports, per file,
the number of records and which keys the saved output npz exposes.  The output
npz is written by controlled_model.py and currently holds
raw_actions / executed_actions / model_actions / raw_model_actions /
model_bfloat16_bits -- no latents, no images, no value.

Read-only.
"""
import json
from collections import Counter
from pathlib import Path

ROOT = Path("/home/Data3/duankaidi/WAMFailureRoutes")
TARGET_KEYS = ("latent", "future", "image", "value", "reward", "predicted")


def main():
    files = sorted(ROOT.rglob("model_queries.jsonl"))
    report = {"files": [], "totals": {"records": 0, "with_latent": 0, "with_image": 0,
                                      "with_value": 0}}
    for path in files:
        records = 0
        keys = Counter()
        has_target = Counter()
        with path.open(encoding="utf-8", errors="replace") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    entry = json.loads(line)
                except json.JSONDecodeError:
                    continue
                records += 1
                reply = entry.get("reply", {})
                for key in reply:
                    keys[key] += 1
                for key in reply:
                    lowered = key.lower()
                    for target in TARGET_KEYS:
                        if target in lowered:
                            has_target[target] += 1
        entry = {"path": str(path), "records": records,
                 "reply_keys": dict(keys), "target_key_hits": dict(has_target)}
        report["files"].append(entry)
        report["totals"]["records"] += records
        for target in ("latent", "image", "value"):
            if has_target.get(target):
                report["totals"]["with_" + target] += has_target[target]

    report["conclusion"] = (
        "no stored reply carries imagined latents, future images or a native value; "
        "the model process returns only action arrays plus timing and memory stats, "
        "so stage 3 must regenerate and cache the imagination for the needed candidates"
        if not any(report["totals"][k] for k in ("with_latent", "with_image", "with_value"))
        else "some replies already carry imagination or value fields; reuse them")
    out = Path(__file__).with_name("query_record_audit.json")
    out.write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"files": len(files), "totals": report["totals"],
                      "conclusion": report["conclusion"]}, indent=1))
    for entry in report["files"][:6]:
        print(f"  {entry['records']:6d}  {entry['path'].split('/')[-4:]}  "
              f"keys={sorted(entry['reply_keys'])}")


if __name__ == "__main__":
    main()
