"""Bounded candidate generation using execution-preceding inputs only."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np

from . import __version__
from .core import ContractError, ensure_preexecution_input, package_code_sha256, sha256, validate_action
from .models import Prediction


def _validate_prediction(preexecution: dict, prediction: Prediction) -> None:
    if prediction.candidate_id != preexecution["candidate_id"] or prediction.state_id != preexecution["state_id"]:
        raise ContractError("prediction does not belong to candidate")
    if prediction.source_group != preexecution["source_group"] or prediction.candidate_slot != preexecution["candidate_slot"]:
        raise ContractError("prediction source/slot does not match candidate")
    if set(prediction.event_prediction) != {"E_contact", "E_lift", "E_hold", "E_drop"}:
        raise ContractError("prediction event schema mismatch")
    binary_events = [value for name, value in prediction.event_prediction.items() if name != "E_hold"]
    values = binary_events + [prediction.event_prediction["E_hold"], prediction.success_probability,
                              prediction.reliability, prediction.repeat_variance_prediction]
    if not np.isfinite(values).all() or any(not 0 <= value <= 1 for value in binary_events):
        raise ContractError("prediction has invalid probability or non-finite event value")
    if (prediction.event_prediction["E_hold"] < 0 or not 0 <= prediction.success_probability <= 1 or
            not 0 <= prediction.reliability <= 1 or not 0 <= prediction.repeat_variance_prediction <= .25):
        raise ContractError("prediction has out-of-range reliability or outcome value")


@dataclass(frozen=True)
class Candidate:
    candidate_id: str
    parent_candidate_id: str
    parent_action_sha256: str
    method: str
    action: np.ndarray
    candidate_slot: int
    seed: int
    changed_elements: int
    changed_dimensions: list[int]
    reason: str
    source_group: str
    state_id: str
    protocol_sha256: str
    code_version: str
    code_sha256: str
    input_file_sha256: str
    calibration_sha256: str | None = None
    edits: list[dict] | None = None
    prediction_only: bool = True
    offset_target_cm: float | None = None
    offset_linear_predicted_cm: float | None = None
    offset_axis: str | None = None

    def as_dict(self) -> dict:
        return {"candidate_id": self.candidate_id, "parent_candidate_id": self.parent_candidate_id,
                "parent_action_sha256": self.parent_action_sha256, "method": self.method,
                "action": self.action.tolist(), "candidate_slot": self.candidate_slot,
                "seed": self.seed, "changed_elements": self.changed_elements,
                "changed_dimensions": self.changed_dimensions, "reason": self.reason,
                "source_group": self.source_group, "state_id": self.state_id,
                "protocol_sha256": self.protocol_sha256, "code_version": self.code_version,
                "code_sha256": self.code_sha256, "input_file_sha256": self.input_file_sha256,
                "calibration_sha256": self.calibration_sha256,
                "edits": self.edits or [],
                "prediction_only": self.prediction_only, "action_sha256": sha256(self.action.tolist()),
                "offset_target_cm": self.offset_target_cm,
                "offset_linear_predicted_cm": self.offset_linear_predicted_cm,
                "offset_axis": self.offset_axis}


def _seed(parent: str, method: str, seed: int) -> int:
    return int.from_bytes(hashlib.sha256(f"{parent}|{method}|{seed}".encode()).digest()[:8], "big")


def repair_template(action, prediction):
    delta = np.zeros_like(action)
    values = prediction.event_prediction
    risks = {'E_contact': 1-values['E_contact'], 'E_lift': 1-values['E_lift'],
             'E_hold': np.clip((3-values['E_hold'])/3,0,1), 'E_drop': values['E_drop']}
    event = max(risks, key=risks.get)
    if risks[event] <= .5:
        return delta, 'no event risk exceeds .5; preserve parent action'
    if event == 'E_contact':
        delta[-4:,6] = .10
    elif event == 'E_hold':
        delta[-4:,6] = .10
    elif event == 'E_lift':
        delta[-4:,2] = .05
    else:
        delta[-4:,2] = .08; delta[-4:,6] = .05
    return delta, f'predicted {event} risk {risks[event]:.3f}: fixed bounded repair rule'


def validate_offset_calibration(calibration: dict) -> str:
    required = {"calibration_id", "source", "target_cm", "measured_m_per_unit_step", "channels", "sha256"}
    if type(calibration) is not dict or set(calibration) != required:
        raise ContractError(f"offset calibration must contain exactly {sorted(required)}")
    if not calibration["calibration_id"] or not calibration["source"] or calibration["target_cm"] != 5.0:
        raise ContractError("offset calibration must bind a measured source and a 5 cm target")
    slopes = calibration["measured_m_per_unit_step"]
    if type(slopes) is not dict or set(slopes) != {"x", "y", "z"}:
        raise ContractError("offset calibration requires x/y/z slopes")
    if any(type(value) not in (int, float) or not np.isfinite(value) or value <= 0 for value in slopes.values()):
        raise ContractError("offset calibration slopes must be finite positive values")
    if calibration["channels"] != {"x": 0, "y": 1, "z": 2}:
        raise ContractError("offset calibration action-channel mapping mismatch")
    if (type(calibration["sha256"]) is not str or len(calibration["sha256"]) != 64 or
            any(value not in "0123456789abcdef" for value in calibration["sha256"])):
        raise ContractError("offset calibration requires a lowercase SHA-256")
    if calibration["sha256"] != sha256({key: value for key, value in calibration.items() if key != "sha256"}):
        raise ContractError("offset calibration content hash mismatch")
    return calibration["sha256"]


def generate_candidate(preexecution: dict, prediction: Prediction, *, method: str, seed: int = 195,
                       candidate_slot: int, delta_bound: float = .35, max_changed_elements: int = 32,
                       protocol_sha256: str, input_file_sha256: str,
                       blind_offset_calibration: dict | None = None) -> Candidate:
    required = {"source_group", "state_id", "candidate_id", "candidate_slot", "task",
                "action", "model_input"}
    if set(preexecution) != required: raise ContractError("candidate generator requires only pre-execution fields")
    ensure_preexecution_input(preexecution['model_input'])
    _validate_prediction(preexecution, prediction)
    if type(candidate_slot) is not int or candidate_slot != preexecution["candidate_slot"]:
        raise ContractError("candidate slot does not match frozen prediction")
    if type(candidate_slot) is not int or candidate_slot < 0: raise ContractError("candidate_slot must be non-negative")
    if not np.isfinite(delta_bound) or not 0 < delta_bound <= 2: raise ContractError("invalid action delta bound")
    if type(max_changed_elements) is not int or not 0 <= max_changed_elements <= 112:
        raise ContractError("invalid changed-element cap")
    if type(seed) is not int or not 0 <= seed < 2**32: raise ContractError("seed must be uint32")
    if not all(isinstance(value, str) and len(value) == 64 for value in (protocol_sha256, input_file_sha256)):
        raise ContractError("candidate generation requires protocol/input SHA-256 bindings")
    if method not in {"event_repair", "blind_offset", "random_edit", "native", "unchanged"}:
        raise ContractError(f"unknown method {method}")
    calibration_sha256 = None
    offset_target_cm = offset_linear_predicted_cm = None
    offset_axis = None
    if method == "blind_offset":
        if blind_offset_calibration is None:
            raise ContractError("5 cm offset requires an explicit reviewed calibration input")
        calibration_sha256 = validate_offset_calibration(blind_offset_calibration)
    action = validate_action(preexecution["action"]).copy()
    parent_hash = sha256(action.tolist())
    identity = sha256([preexecution[name] for name in ("source_group", "state_id", "candidate_id", "candidate_slot")])
    derived_seed = _seed(identity, method, seed)
    rng = np.random.default_rng(derived_seed)
    delta = np.zeros_like(action)
    if method == "event_repair":
        delta, reason = repair_template(action,prediction)
    elif method == "blind_offset":
        axes = ("x", "y", "z")
        feasible = []
        for axis in axes:
            dimension = blind_offset_calibration['channels'][axis]
            action_delta = (blind_offset_calibration['target_cm'] / 100 /
                            (blind_offset_calibration['measured_m_per_unit_step'][axis] * 16))
            if action_delta > delta_bound or action_delta >= 1 or max_changed_elements < 16:
                continue
            for sign in (-1, 1):
                headroom = action[:, dimension] + 1 if sign < 0 else 1 - action[:, dimension]
                if np.all(headroom + 1e-12 >= action_delta):
                    feasible.append((axis, dimension, sign, action_delta))
        if not feasible:
            raise ContractError('no unclipped axis/sign can realize the frozen blind-offset target')
        axis, dimension, sign, action_delta = feasible[int(rng.integers(len(feasible)))]
        feasible_axes = ','.join(('+' if item[2] > 0 else '-') + item[0] for item in feasible)
        delta[:, dimension] = sign * action_delta
        offset_axis = ('-' if sign < 0 else '+') + axis
        offset_target_cm = float(blind_offset_calibration['target_cm'])
        reason = f"seeded blind 5 cm {offset_axis} offset from feasible set [{feasible_axes}] using reviewed calibration"
    elif method == "random_edit":
        template,_ = repair_template(action,prediction)
        doses = np.abs(template[template != 0]); indices = rng.choice(action.size, size=len(doses), replace=False)
        delta.flat[indices] = rng.permutation(doses)*rng.choice([-1,1],size=len(doses))
        reason = 'random locations/signs; same pre-clipping edit count and magnitudes as the targeted arm'
    else:
        reason = "native unchanged action"
    delta = np.clip(delta, -delta_bound, delta_bound)
    output = validate_action(np.clip(action + delta, -1, 1))
    if method == 'blind_offset':
        realized = output[:,blind_offset_calibration['channels'][axis]] - action[:,blind_offset_calibration['channels'][axis]]
        offset_linear_predicted_cm = float(realized.sum()*blind_offset_calibration['measured_m_per_unit_step'][axis]*100)
        if not np.isclose(abs(offset_linear_predicted_cm),offset_target_cm,rtol=0,atol=1e-8):
            raise ContractError('action clipping makes the blind physical offset differ from target')
    changed = output != action
    changed_count = int(changed.sum())
    if changed_count > max_changed_elements: raise ContractError("candidate exceeds changed-element cap after clipping")
    edits = [{"step": int(step), "dimension": int(dimension),
              "delta": float(output[step, dimension] - action[step, dimension])}
             for step, dimension in np.argwhere(changed)]
    cid = "generated_" + sha256([identity, method, seed, protocol_sha256])[:32]
    candidate = Candidate(cid, preexecution["candidate_id"], parent_hash, method, output, candidate_slot,
        seed, changed_count, np.flatnonzero(changed.any(axis=0)).astype(int).tolist(), reason,
                     preexecution["source_group"], preexecution["state_id"], protocol_sha256,
        __version__, package_code_sha256(), input_file_sha256, calibration_sha256, edits, True,
        offset_target_cm, offset_linear_predicted_cm, offset_axis)
    return candidate
