"""Append-only provenance records and pre-outcome freeze verification."""
from __future__ import annotations

import json
import os
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

from .core import ContractError, Record, file_sha256, output_path_guard, package_code_sha256, sha256


def bind_candidates(candidates, records, predictions, protocol_hash, input_hash, *, producer_code_sha256=None):
    if producer_code_sha256 is None: producer_code_sha256 = package_code_sha256()
    parents = {row.candidate_key: row for row in records}
    frozen = {tuple(row['candidate_key']): row for row in predictions}
    for candidate in candidates:
        key = (candidate['source_group'], candidate['state_id'], candidate['parent_candidate_id'])
        if key not in frozen or key not in parents:
            raise ContractError('candidate has no frozen parent prediction')
        row, parent = frozen[key], parents[key]
        expected = {'prediction_id': row['prediction_id'], 'prediction_record_sha256': row['record_sha256'],
                    'prediction_created_ns': row['prediction_created_ns']}
        if (candidate['provenance'] != expected or candidate['protocol_sha256'] != protocol_hash or
                candidate['input_file_sha256'] != input_hash or candidate['code_sha256'] != producer_code_sha256 or
                candidate['candidate_slot'] != parent.candidate_slot or candidate['parent_action_sha256'] != sha256(parent.action.tolist())):
            raise ContractError('candidate belongs to another prediction, input, protocol or code')
        action = np.asarray(candidate['action']); edits = [{'step': int(step), 'dimension': int(dim),
                'delta': float(action[step, dim] - parent.action[step, dim])} for step, dim in np.argwhere(action != parent.action)]
        if (edits != candidate['edits'] or len(edits) != candidate['changed_elements'] or
                sha256(action.tolist()) != candidate['action_sha256']):
            raise ContractError('frozen candidate edits do not describe the actual parent/action difference')


def append_event(path: str | Path, event: dict[str, Any], *, sequence: int | None = None) -> None:
    path = Path(path)
    if not path.exists():
        output_path_guard(path)
    elif path.stat().st_size == 0:
        output_path_guard(path, must_be_new=False)
    if sequence is None:
        with path.open(encoding="utf-8") as handle:
            sequence = sum(1 for line in handle if line.strip())
    payload = dict(event)
    payload["sequence"] = sequence
    payload["created_ns"] = time.time_ns()
    payload["event_sha256"] = sha256(payload)
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def verify_ledger(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    if not path.is_file():
        raise ContractError(f"ledger missing: {path}")
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    for index, row in enumerate(rows):
        if row.get("sequence") != index:
            raise ContractError("ledger sequence gap")
        expected = sha256({key: value for key, value in row.items() if key != "event_sha256"})
        if expected != row.get("event_sha256"):
            raise ContractError(f"ledger hash mismatch at sequence {index}")
    return {"rows": len(rows), "sha256": file_sha256(path), "status": "pass"}


def verify_prediction_before_outcome(predictions: list[dict[str, Any]], ledger_path: str | Path,
                                     records: list[Record], *, require_real_time: bool = True) -> None:
    ledger = verify_ledger(ledger_path)
    entries = [json.loads(line) for line in Path(ledger_path).read_text(encoding="utf-8").splitlines() if line.strip()]
    frozen = {row.get("prediction_id"): row for row in entries if row.get("kind") == "prediction_frozen"}
    if (len(frozen) != len(predictions) or
            set(frozen) != {row.get("prediction_id") for row in predictions}):
        raise ContractError("prediction ledger coverage mismatch")
    expected: dict[tuple[str, str, str], list[Record]] = {}
    for record in records:
        expected.setdefault(record.candidate_key, []).append(record)
    for prediction in predictions:
        entry = frozen.get(prediction.get("prediction_id"))
        if (not entry or entry.get("outcome_seen") is not False or
                entry.get("record_sha256") != prediction.get("record_sha256") or
                entry.get("input_file_sha256") != prediction.get("input_file_sha256") or
                entry.get("protocol_sha256") != prediction.get("protocol_sha256") or
                entry.get("created_ns", 0) <= 0):
            raise ContractError("prediction ledger entry invalid or missing")
        if prediction.get("prediction_created_ns", 0) > entry["created_ns"]:
            raise ContractError("prediction payload timestamp is later than ledger freeze")
        key = tuple(prediction.get("candidate_key", []))
        candidate_records = expected.get(key)
        if candidate_records is None:
            raise ContractError(f"ledger prediction absent from expected inputs: {key}")
        synthetic_fixture = all(record.raw.get("fixture_kind") == "synthetic_dry_run" for record in candidate_records)
        if require_real_time and not synthetic_fixture:
            for record in candidate_records:
                if record.success is not None:
                    outcome_time = record.raw["outcome"]["observed_at_ns"]
                    if outcome_time <= entry["created_ns"]:
                        raise ContractError(f"outcome was visible before prediction freeze: {key}/{record.repeat_id}")


def verify_candidate_before_outcome(candidates: list[dict[str, Any]], outcomes: list[dict[str, Any]],
                                   ledger_path: str | Path, *, require_real_time: bool = True) -> None:
    verify_ledger(ledger_path)
    entries = [json.loads(line) for line in Path(ledger_path).read_text(encoding="utf-8").splitlines() if line.strip()]
    frozen = {row.get("candidate_id"): row for row in entries if row.get("kind") == "candidate_frozen"}
    if len(frozen) != len(candidates) or set(frozen) != {row.get("candidate_id") for row in candidates}:
        raise ContractError("candidate ledger coverage mismatch")
    for candidate in candidates:
        entry = frozen[candidate["candidate_id"]]
        if (entry.get("outcome_seen") is not False or entry.get("record_sha256") != candidate.get("record_sha256")
                or entry.get("prediction_record_sha256") != candidate.get("provenance", {}).get("prediction_record_sha256")):
            raise ContractError("candidate freeze provenance mismatch")
        prediction_created_ns = candidate.get("provenance", {}).get("prediction_created_ns")
        if (type(prediction_created_ns) is not int or prediction_created_ns < 1 or
                type(entry.get("created_ns")) is not int or entry["created_ns"] <= prediction_created_ns):
            raise ContractError("candidate freeze did not follow its prediction freeze")
    for outcome in outcomes:
        candidate = frozen.get(outcome.get("generated_candidate_id"))
        if candidate is None:
            raise ContractError("outcome references an unfrozen candidate")
        if type(outcome.get("observed_at_ns")) is not int or outcome["observed_at_ns"] < 1:
            raise ContractError("generated outcome acquisition timestamp is invalid")
        if require_real_time and outcome["observed_at_ns"] <= candidate["created_ns"]:
            raise ContractError("generated outcome is not later than candidate freeze")


def write_error_record(command: str, error: Exception, *, output: str | Path | None = None) -> Path | None:
    try:
        root = Path.cwd() / ".paired_action_hypotheses_v1_errors"
        root.mkdir(parents=True, exist_ok=True)
        timestamp = time.time_ns()
        path = root / f"{timestamp}.json"
        payload = {"command": command, "error_type": type(error).__name__, "error": str(error),
                   "requested_output": None if output is None else str(output), "created_ns": timestamp}
        with path.open("x", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(payload, ensure_ascii=False, sort_keys=True) + "\n")
        return path
    except OSError:
        return None


def freeze_prediction_rows(rows: list[dict[str, Any]], records: list[Record], *, protocol_hash: str,
                           input_hash: str | None = None, producer_code_sha256: str | None = None) -> list[dict[str, Any]]:
    if producer_code_sha256 is None: producer_code_sha256 = package_code_sha256()
    expected = {record.candidate_key: record for record in records}
    seen = set()
    for row in rows:
        key = tuple(row.get("candidate_key", []))
        if key in seen or key not in expected:
            raise ContractError(f"prediction identity is missing or duplicated: {key}")
        seen.add(key)
        if row.get("protocol_sha256") != protocol_hash or row.get("outcome_seen") is not False:
            raise ContractError("prediction is not pre-outcome or protocol-bound")
        if row.get('code_sha256') != producer_code_sha256:
            raise ContractError('prediction was frozen by different code')
        if input_hash is not None and row.get("input_file_sha256") != input_hash:
            raise ContractError("prediction raw input file hash mismatch")
        record = expected[key]
        from .core import record_to_preexecution
        pre = record_to_preexecution(record)
        if row.get("input_sha256") != sha256(pre):
            raise ContractError(f"prediction input hash mismatch: {key}")
        prediction = row.get("prediction")
        if not isinstance(prediction, dict):
            raise ContractError(f"prediction output hash mismatch: {key}")
        if not isinstance(row.get("pairwise_differences"), list):
            raise ContractError(f"pairwise difference output missing: {key}")
        if row.get("output_sha256") != sha256({"prediction": prediction,
                                                "pairwise_differences": row["pairwise_differences"]}):
            raise ContractError(f"prediction output hash mismatch: {key}")
        if type(row.get("prediction_created_ns")) is not int or row["prediction_created_ns"] < 1:
            raise ContractError(f"prediction timestamp missing: {key}")
        if row.get("record_sha256") != sha256({name: value for name, value in row.items() if name != "record_sha256"}):
            raise ContractError(f"prediction record hash mismatch: {key}")
        prediction_fields = {"candidate_id", "state_id", "source_group", "candidate_slot", "event_prediction",
                             "success_probability", "reliability", "repeat_variance_prediction", "uncertainty",
                             "model_name", "model_version"}
        if set(prediction) != prediction_fields:
            raise ContractError(f"prediction schema mismatch: {key}")
        if set(prediction["event_prediction"]) != {"E_contact", "E_lift", "E_hold", "E_drop"}:
            raise ContractError(f"prediction event schema mismatch: {key}")
        if set(prediction["uncertainty"]) not in (set(), {"E_contact", "E_lift", "E_hold", "E_drop"}):
            raise ContractError(f"prediction uncertainty schema mismatch: {key}")
        probability_values = [prediction[name] for name in
                              ("success_probability", "reliability", "repeat_variance_prediction")]
        probability_values.extend(value for name, value in prediction["event_prediction"].items() if name != "E_hold")
        probability_values.extend(prediction["uncertainty"].values())
        if (not np.isfinite(probability_values + [prediction["event_prediction"]["E_hold"]]).all() or
                any(not 0 <= value <= 1 for value in probability_values) or
                not 0 <= prediction["event_prediction"]["E_hold"] or
                not 0 <= prediction["repeat_variance_prediction"] <= .25):
            raise ContractError(f"prediction values out of range: {key}")
        if (prediction.get("candidate_id") != record.candidate_id or prediction.get("candidate_slot") != record.candidate_slot or
                prediction.get("state_id") != record.state_id or prediction.get("source_group") != record.source_group):
            raise ContractError(f"prediction identity mismatch: {key}")
    if seen != set(expected):
        raise ContractError("prediction set does not cover every unique candidate")
    return rows


def write_jsonl(rows: list[dict[str, Any]], path: str | Path) -> Path:
    target = output_path_guard(path)
    target.write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows), encoding="utf-8")
    return target


def freeze_predictions_before_outcomes(rows: list[dict[str, Any]], path: str | Path,
                                      ledger_path: str | Path) -> Path:
    target = Path(path)
    ledger_target = Path(ledger_path)
    if target.exists() or ledger_target.exists():
        raise ContractError("prediction output or ledger already exists")
    if not rows:
        raise ContractError("cannot freeze an empty prediction set")
    if any(row.get("outcome_seen") is not False for row in rows):
        raise ContractError("prediction set must be outcome-blind")
    output_path_guard(target)
    output_path_guard(ledger_target)
    ledger_target.touch(exist_ok=False)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=target.parent, delete=False) as handle:
            temporary_path = Path(handle.name)
            for sequence, row in enumerate(rows):
                handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
                append_event(ledger_target, {"kind": "prediction_frozen",
                                             "prediction_id": row["prediction_id"],
                                             "record_sha256": row["record_sha256"],
                                             "input_file_sha256": row["input_file_sha256"],
                                             "protocol_sha256": row["protocol_sha256"],
                                             "outcome_seen": False}, sequence=sequence)
            handle.flush(); os.fsync(handle.fileno())
        os.replace(temporary_path, target)
    except Exception:
        if temporary_path and temporary_path.exists():
            temporary_path.unlink()
        raise
    verify_ledger(ledger_target)
    return target


def freeze_candidates_before_outcomes(rows: list[dict[str, Any]], path: str | Path,
                                     ledger_path: str | Path) -> Path:
    target = Path(path)
    ledger_target = Path(ledger_path)
    if target.exists() or ledger_target.exists():
        raise ContractError("candidate output or ledger already exists")
    if not rows or any(row.get("prediction_only") is not True for row in rows):
        raise ContractError("candidate set must be non-empty and prediction-only")
    methods = {row.get("method") for row in rows}
    if methods != {"event_repair", "blind_offset", "random_edit", "native", "unchanged"}:
        raise ContractError("candidate freeze requires the full predeclared method family")
    cells = [(row.get("method"), row.get("source_group"), row.get("state_id")) for row in rows]
    if len(set(cells)) != len(cells):
        raise ContractError("duplicate candidate method/source/state cell")
    coverage = {method: {(row["source_group"], row["state_id"]) for row in rows if row["method"] == method}
                for method in methods}
    if len({frozenset(value) for value in coverage.values()}) != 1:
        raise ContractError("candidate methods do not share source/state coverage")
    if any(sum(row["method"] == method for row in rows) != len(coverage[method]) for method in methods):
        raise ContractError("each generation method must freeze exactly one candidate per source/state")
    output_path_guard(target); output_path_guard(ledger_target)
    ledger_target.touch(exist_ok=False)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=target.parent, delete=False) as handle:
            temporary_path = Path(handle.name)
            for sequence, row in enumerate(rows):
                handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
                append_event(ledger_target, {"kind": "candidate_frozen", "candidate_id": row["candidate_id"],
                                             "record_sha256": row["record_sha256"],
                                             "prediction_record_sha256": row["provenance"]["prediction_record_sha256"],
                                             "prediction_created_ns": row["provenance"]["prediction_created_ns"],
                                             "outcome_seen": False}, sequence=sequence)
            handle.flush(); os.fsync(handle.fileno())
        os.replace(temporary_path, target)
    except Exception:
        if temporary_path and temporary_path.exists(): temporary_path.unlink()
        raise
    verify_ledger(ledger_target)
    return target

