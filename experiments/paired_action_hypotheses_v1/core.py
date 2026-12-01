"""Strict data contracts and provenance primitives."""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

EVENTS = ("E_contact", "E_lift", "E_hold", "E_drop")
EVENT_DIRECTIONS = {"E_contact": 1, "E_lift": 1, "E_hold": 1, "E_drop": -1}
IDENTITY_FIELDS = ("source_group", "state_id", "candidate_id", "candidate_slot", "repeat_id")
CANDIDATE_FIELDS = ("source_group", "state_id", "candidate_id")


class ContractError(ValueError):
    """Raised for any contract violation; callers must stop rather than repair."""


def canonical(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")


def sha256(value: Any) -> str:
    payload = bytes(value) if isinstance(value, (bytes, bytearray)) else canonical(value)
    return hashlib.sha256(payload).hexdigest()


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def package_code_sha256() -> str:
    root = Path(__file__).resolve().parent
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*.py")):
        digest.update(path.relative_to(root).as_posix().encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def protocol_sha256(protocol_path: str | Path) -> str:
    return file_sha256(protocol_path)


def ensure_preexecution_input(model_input: Any) -> None:
    if not isinstance(model_input, dict) or set(model_input) != {"observation", "language"}:
        raise ContractError("model_input accepts only observation and language")
    observation = model_input["observation"]
    if (not isinstance(observation, dict) or not {"proprio"} <= set(observation)
            or not set(observation) <= {"proprio", "sensor_file_sha256", "task_sha256"}):
        raise ContractError("observation accepts the measured proprio vector and an optional bound sensor file")
    vector = np.asarray(observation["proprio"])
    if vector.ndim != 1 or not vector.size or vector.dtype.kind not in 'iuf' or not np.isfinite(vector).all():
        raise ContractError("invalid proprio vector")
    for name in ('sensor_file_sha256', 'task_sha256'):
        if name not in observation: continue
        digest = observation[name]
        if type(digest) is not str or len(digest) != 64 or set(digest) - set('0123456789abcdef'):
            raise ContractError(f'{name} must be a lowercase SHA-256')


def _finite_tree(value: Any, path: str = "$") -> None:
    if isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, (bool, np.bool_)):
        if not math.isfinite(float(value)):
            raise ContractError(f"non-finite numeric value at {path}")
    elif isinstance(value, list):
        for index, child in enumerate(value): _finite_tree(child, f"{path}[{index}]")
    elif isinstance(value, dict):
        for key, child in value.items(): _finite_tree(child, f"{path}.{key}")


def validate_action(action: Any, shape: tuple[int, int] = (16, 7), low: float = -1.0, high: float = 1.0) -> np.ndarray:
    raw = np.asarray(action, dtype=object)
    if any(not isinstance(value, (int, float, np.integer, np.floating)) or isinstance(value, (bool, np.bool_)) for value in raw.flat):
        raise ContractError("action must contain numeric commands")
    array = raw.astype(np.float64)
    if array.shape != shape: raise ContractError(f"action shape {array.shape} != {shape}")
    if not np.isfinite(array).all(): raise ContractError("action contains non-finite values")
    if np.any(array < low) or np.any(array > high): raise ContractError(f"action outside [{low}, {high}]")
    return array


def _validate_events(events: Any) -> dict[str, float]:
    if not isinstance(events, dict) or set(events) != set(EVENTS):
        raise ContractError(f"events must contain exactly {EVENTS}")
    result = {}
    for name, value in events.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
            raise ContractError(f"invalid event value for {name}")
        if name != "E_hold" and float(value) not in (0.0, 1.0):
            raise ContractError(f"binary event {name} must be 0/1")
        if name == "E_hold" and (float(value) < 0 or float(value) != math.floor(float(value))):
            raise ContractError("E_hold must remain a non-negative integer-valued frame count")
        result[name] = float(value)
    return result


@dataclass(frozen=True)
class Record:
    source_group: str
    state_id: str
    task: str
    candidate_id: str
    candidate_slot: int
    repeat_id: int
    initial_conditions: dict[str, int]
    action: np.ndarray
    model_input: dict[str, Any]
    success: bool | None
    events: dict[str, float] | None
    raw: dict[str, Any]

    @property
    def candidate_key(self) -> tuple[str, str, str]:
        return self.source_group, self.state_id, self.candidate_id

    @property
    def unit_key(self) -> tuple[str, str, str, int, int]:
        return self.source_group, self.state_id, self.candidate_id, self.candidate_slot, self.repeat_id


def validate_record(raw: Any, *, require_outcome: bool = False) -> Record:
    if type(raw) is not dict: raise ContractError("each JSONL row must be an object")
    required = set(IDENTITY_FIELDS) | {"task", "action", "model_input", "initial_conditions"}
    unknown = sorted(set(raw) - (required | {"outcome", "fixture_kind"}))
    missing = sorted(required - set(raw))
    if unknown: raise ContractError(f"unknown fields: {unknown}")
    if missing: raise ContractError(f"missing fields: {missing}")
    if "fixture_kind" in raw and raw["fixture_kind"] != "synthetic_dry_run":
        raise ContractError("unknown fixture_kind")
    for field in ("source_group", "state_id", "candidate_id", "task"):
        if type(raw[field]) is not str or not raw[field]: raise ContractError(f"invalid {field}")
    for field in ("candidate_slot", "repeat_id"):
        if type(raw[field]) is not int or raw[field] < 0: raise ContractError(f"invalid {field}")
    conditions = raw["initial_conditions"]
    if type(conditions) is not dict or set(conditions) != {"start_contact", "start_lifted", "remaining_horizon"}:
        raise ContractError("initial_conditions must contain start_contact/start_lifted/remaining_horizon")
    if type(conditions["start_contact"]) is not int or conditions["start_contact"] not in (0, 1):
        raise ContractError("start_contact must be 0/1")
    if type(conditions["start_lifted"]) is not int or conditions["start_lifted"] not in (0, 1):
        raise ContractError("start_lifted must be 0/1")
    if type(conditions["remaining_horizon"]) is not int or conditions["remaining_horizon"] < 1:
        raise ContractError("remaining_horizon must be a positive integer")
    action = validate_action(raw["action"])
    _finite_tree(raw["model_input"]); ensure_preexecution_input(raw["model_input"])
    if not isinstance(raw["model_input"].get("observation"), dict): raise ContractError("model_input.observation must be an object")
    if not isinstance(raw["model_input"].get("language"), str): raise ContractError("model_input.language must be a string")
    if "outcome" in raw and raw["outcome"] is None: raise ContractError("null outcome is invalid")
    outcome = raw.get("outcome")
    if outcome is None:
        if require_outcome: raise ContractError("outcome is required")
        success = events = None
    else:
        if (type(outcome) is not dict or set(outcome) != {"success", "events", "observed_at_ns"}
                or type(outcome["success"]) is not bool or type(outcome["observed_at_ns"]) is not int
                or outcome["observed_at_ns"] < 1):
            raise ContractError("outcome must contain boolean success, events, and positive UTC epoch nanoseconds observed_at_ns")
        success, events = outcome["success"], _validate_events(outcome["events"])
    return Record(raw["source_group"], raw["state_id"], raw["task"], raw["candidate_id"], raw["candidate_slot"],
                  raw["repeat_id"], conditions, action, raw["model_input"], success, events, raw)


def unique_keys(pairs: list[tuple]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result: raise ContractError(f"duplicate JSON field: {key}")
        result[key] = value
    return result


def read_rows(path: str | Path) -> list[dict]:
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    if not lines or any(not line.strip() for line in lines): raise ContractError(f"empty JSONL or blank row: {path}")
    rows = [json.loads(line, object_pairs_hook=unique_keys) for line in lines]
    if not all(type(row) is dict for row in rows): raise ContractError("expected JSONL objects")
    return rows


def load_jsonl(path: str | Path, *, require_outcome: bool = False, pre_only: bool = False) -> list[Record]:
    path = Path(path)
    if not path.is_file(): raise ContractError(f"input does not exist: {path}")
    rows, seen = [], set()
    action_hashes, input_hashes, slot_map = {}, {}, {}
    with path.open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            try:
                raw = json.loads(line, object_pairs_hook=unique_keys)
                if pre_only and "outcome" in raw: raise ContractError("outcome field forbidden in pre-execution input")
                row = validate_record(raw, require_outcome=require_outcome)
            except (json.JSONDecodeError, ContractError) as error:
                raise ContractError(f"{path}:{line_no}: {error}") from error
            if row.unit_key in seen: raise ContractError(f"duplicate unit identity {row.unit_key}")
            seen.add(row.unit_key)
            action_hash, input_hash = sha256(row.action.tolist()), sha256(row.model_input)
            if row.candidate_key in action_hashes:
                if action_hashes[row.candidate_key] != action_hash or input_hashes[row.candidate_key] != input_hash:
                    raise ContractError(f"action/model input changes across repeats: {row.candidate_key}")
                if slot_map[row.candidate_key] != row.candidate_slot: raise ContractError("candidate slot changes across repeats")
            action_hashes[row.candidate_key], input_hashes[row.candidate_key], slot_map[row.candidate_key] = action_hash, input_hash, row.candidate_slot
            rows.append(row)
    if not rows: raise ContractError("input contains no records")
    return rows


def validate_grid(rows: list[Record], repeats: set[int], candidate_count: int) -> None:
    if not repeats or len(repeats) != max(repeats) - min(repeats) + 1:
        raise ContractError("repeat IDs must be a non-empty consecutive set")
    if type(candidate_count) is not int or candidate_count < 1:
        raise ContractError("candidate_count must be a positive integer")
    if not rows or len({row.raw.get('fixture_kind') for row in rows}) != 1:
        raise ContractError('empty grid or mixed synthetic and real records')
    source_tasks, state_meta, candidates = {}, {}, {}
    cell_seen = set()
    for row in rows:
        if row.repeat_id not in repeats: raise ContractError(f"unknown repeat {row.repeat_id}")
        if row.source_group in source_tasks and source_tasks[row.source_group] != row.task:
            raise ContractError(f"source/task mapping conflict: {row.source_group}")
        source_tasks[row.source_group] = row.task
        state_key = (row.source_group, row.state_id)
        sensory = {key:value for key,value in row.model_input['observation'].items() if key!='sensor_file_sha256'}
        meta = (row.task, sha256({'language':row.model_input['language'],'observation':sensory}), sha256(row.initial_conditions))
        if state_key in state_meta and state_meta[state_key] != meta:
            raise ContractError(f"state metadata conflict: {state_key}")
        state_meta[state_key] = meta
        key = (*state_key, row.candidate_slot, row.repeat_id)
        if key in cell_seen: raise ContractError(f"duplicate grid cell {key}")
        cell_seen.add(key)
        slots = candidates.setdefault(state_key, {})
        if row.candidate_slot in slots and slots[row.candidate_slot] != row.candidate_id:
            raise ContractError(f"slot identity conflict {key}")
        slots[row.candidate_slot] = row.candidate_id
        if row.events is not None:
            if row.events['E_hold'] > row.initial_conditions['remaining_horizon'] + 1:
                raise ContractError(f"holding time exceeds recorded horizon: {state_key}")
    expected_slots = set(range(candidate_count))
    for state_key, slots in candidates.items():
        if set(slots) != expected_slots: raise ContractError(f"candidate grid incomplete for {state_key}")
        expected_cells = {(*state_key, slot, repeat) for slot in expected_slots for repeat in repeats}
        actual_cells = {cell for cell in cell_seen if cell[:2] == state_key}
        if actual_cells != expected_cells: raise ContractError(f"repeat grid incomplete for {state_key}")


def record_to_preexecution(record: Record) -> dict[str, Any]:
    return {"source_group": record.source_group, "state_id": record.state_id, "task": record.task,
            "candidate_id": record.candidate_id, "candidate_slot": record.candidate_slot,
            "action": record.action.tolist(), "model_input": json.loads(json.dumps(record.model_input, ensure_ascii=False))}


def output_path_guard(path: str | Path, *, must_be_new: bool = True) -> Path:
    target = Path(path).resolve(); lowered = {part.lower() for part in target.parts}
    workspace = Path(__file__).resolve().parents[2]
    server_runs = Path('/home/Data3/duankaidi/WAMFailureRoutes/paired_action_study_runs')
    if not (target.is_relative_to(workspace) or (server_runs.is_absolute() and target.is_relative_to(server_runs.resolve()))):
        raise ContractError(f"refusing output outside workspace or dedicated Data3 run directory: {target}")
    if {"stage0", "stage1", "stage2", ".git"} & lowered: raise ContractError(f"refusing historical output path: {target}")
    if must_be_new and target.exists(): raise ContractError(f"refusing overwrite: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    return target

