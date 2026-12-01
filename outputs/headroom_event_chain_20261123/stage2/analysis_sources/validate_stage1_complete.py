"""Fail-fast completeness guard for the formal stage-1 analysis chain."""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

from missing_cells import scan


def clean(result):
    return not any(result[key] for key in ("extra", "duplicate_keys", "partial_files", "parse_errors"))


def validate(root, protocol, protocol_final, allow_partial=False, candidate_count=4):
    result = scan(root, protocol, protocol_final, candidate_count)
    complete = bool(
        result["missing_cells"] == 0
        and clean(result)
        and all(v["complete_states"] == v["expected_states"] for v in result["layers"].values())
    )
    result["final"] = complete and not allow_partial
    result["partial"] = not complete
    result["mode"] = "exploration" if allow_partial else "final"
    result["coverage"] = ", ".join(f"{layer} {v['complete_states']}/{v['expected_states']}" for layer, v in result["layers"].items())
    result["accepted"] = complete or (allow_partial and clean(result))
    return result


def require_grid(root, protocol, protocol_final, allow_partial=False, candidate_count=4):
    result = validate(root, protocol, protocol_final, allow_partial, candidate_count)
    if not result["accepted"]:
        detail = {key: result[key] for key in ("coverage", "missing", "extra", "duplicate_keys", "partial_files", "parse_errors")}
        detail["run_directory"] = str(root / "runs")
        raise SystemExit(f"stage1 grid rejected: {json.dumps(detail)}")
    return result


def check_exploration_output(root, output):
    output = Path(output).resolve()
    temporary = Path(tempfile.gettempdir()).resolve()
    formal = (Path(root).resolve(), Path(__file__).resolve().parent.parent)
    if (temporary not in output.parents or output.parent == temporary
            or any(directory in output.parents for directory in formal)):
        raise SystemExit("exploration requires an explicit temporary subdirectory outside the experiment tree")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-final", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--allow-partial", action="store_true")
    parser.add_argument("--candidate-count", type=int, default=4)
    args = parser.parse_args()
    if args.allow_partial:
        check_exploration_output(args.root, args.out)
    result = validate(args.root, args.protocol, args.protocol_final, args.allow_partial, args.candidate_count)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"final": result["final"], "partial": result["partial"], "coverage": result["coverage"]}, ensure_ascii=False))
    if not result["accepted"]:
        print("stage1 completeness guard rejected the dataset", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

