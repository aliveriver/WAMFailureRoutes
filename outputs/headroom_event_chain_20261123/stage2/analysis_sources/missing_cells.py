"""Rebuild the frozen stage-1 continuation grid and report missing cells.

The scanner is deliberately independent of the analysis loader.  It uses the
frozen sampling order and the HDF5 metadata, so a malformed HDF5 is
reported rather than silently omitted.  A cell is keyed by the complete
``(state_id, candidate_slot, repetition)`` tuple.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import h5py


def frozen_states(protocol: dict, protocol_final: dict) -> list[str]:
    config = protocol_final["configuration"]
    states = []
    for layer, key in (("M", "n_M"), ("F", "n_F"), ("S", "n_S")):
        states.extend(protocol["order"][layer][: config[key]])
    if len(states) != len(set(states)) or len(states) != config["states_total"]:
        raise ValueError("frozen sampling order does not contain 70 unique states")
    return sorted(set(states))


def scan(root: Path, protocol_path: Path, final_path: Path, candidate_count: int = 4) -> dict:
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    final = json.loads(final_path.read_text(encoding="utf-8"))
    states = frozen_states(protocol, final)
    repetitions = [int(r) for r in final["configuration"]["repetitions"]]
    slots = range(candidate_count)
    expected = {(s, slot, rep) for s in states for slot in slots for rep in repetitions}
    if repetitions != list(range(1, final["configuration"]["K"] + 1)) or len(expected) != final["configuration"]["continuations_total"]:
        raise ValueError("frozen totals or repetitions do not match the grid")
    actual: list[tuple[str, int, int]] = []
    parse_errors = []
    partial = []
    paths_by_key: dict[tuple[str, int, int], list[str]] = defaultdict(list)
    runs_root = root / "runs"
    if not runs_root.is_dir():
        raise ValueError(f"missing run directory: {runs_root}")
    for path in sorted(runs_root.rglob("*.hdf5")):
        if path.name.endswith(".partial.hdf5"):
            partial.append(str(path))
            continue
        try:
            with h5py.File(path, "r") as handle:
                meta = json.loads(handle.attrs["metadata"])
            state, slot, repetition = meta["state_id"], meta["candidate_slot"], meta["repetition"]
            if (not isinstance(state, str) or type(slot) is not int or type(repetition) is not int
                    or state not in states or slot not in slots or repetition not in repetitions):
                raise ValueError(f"invalid identity {(state, slot, repetition)!r}")
            key = (state, slot, repetition)
            actual.append(key)
            paths_by_key[key].append(str(path))
        except (OSError, ValueError, TypeError, KeyError) as exc:
            parse_errors.append({"path": str(path), "error": repr(exc)})
    counts = Counter(actual)
    unique = set(actual)
    duplicate_keys = [{"key": list(key), "paths": paths_by_key[key]} for key in sorted(counts) if counts[key] > 1]
    extra = sorted(unique - expected)
    missing = sorted(expected - unique)
    per_state = {}
    for state in states:
        cols = {rep for rep in repetitions if all(counts[state, slot, rep] == 1 for slot in slots)}
        per_state[state] = {
            "repetitions": sorted(cols),
            "complete": cols == set(repetitions),
            "missing_cells": [list(key) for key in missing if key[0] == state],
        }
    layer_states = {layer: protocol["order"][layer][: final["configuration"][f"n_{layer}"]] for layer in ("M", "F", "S")}
    pilot = {state for layer, count in {"M": 8, "F": 4, "S": 8}.items() for state in layer_states[layer][:count]}
    repair_plan = {(state, slot, rep) for state in states if state not in pilot for slot in slots for rep in (1, 2, 3)}
    missing_set = set(missing)
    layer_summary = {}
    for layer, layer_ids in layer_states.items():
        layer_summary[layer] = {
            "complete_states": sum(per_state[s]["complete"] for s in layer_ids),
            "expected_states": len(layer_ids),
            "missing_by_repetition": {str(r): sum((s, slot, r) in missing_set for s in layer_ids for slot in slots) for r in repetitions},
        }
    return {
        "schema_version": 1,
        "root": str(root),
        "states_expected": len(states),
        "expected_cells": len(expected),
        "files_complete": len(actual),
        "unique_cells": len(unique),
        "missing_cells": len(missing),
        "repair_plan_matches": len(pilot) == 20 and len(missing) == 600 and missing_set == repair_plan and not (extra or duplicate_keys or partial or parse_errors),
        "pilot_states": sorted(pilot),
        "missing": [list(k) for k in missing],
        "extra": [list(k) for k in extra],
        "duplicate_keys": duplicate_keys,
        "partial_files": partial,
        "parse_errors": parse_errors,
        "per_state": per_state,
        "layers": layer_summary,
        "missing_repetition_counts": dict(Counter(k[2] for k in missing)),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-final", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--candidate-count", type=int, default=4)
    args = parser.parse_args()
    result = scan(args.root, args.protocol, args.protocol_final, args.candidate_count)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("expected_cells", "unique_cells", "missing_cells", "extra", "duplicate_keys", "partial_files", "parse_errors")}, ensure_ascii=False))
    return 0 if result["repair_plan_matches"] else 2


if __name__ == "__main__":
    raise SystemExit(main())

