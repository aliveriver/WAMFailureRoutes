"""Pre-execution model adapters and a deterministic CPU fake model."""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np

from . import __version__
from .core import (ContractError, EVENTS, EVENT_DIRECTIONS, Record, ensure_preexecution_input,
                   package_code_sha256, record_to_preexecution, sha256)


@dataclass(frozen=True)
class Prediction:
    candidate_id: str
    state_id: str
    source_group: str
    candidate_slot: int
    event_prediction: dict[str, float]
    success_probability: float
    reliability: float
    repeat_variance_prediction: float
    uncertainty: dict[str, float]
    model_name: str
    model_version: str

    def as_dict(self) -> dict[str, Any]:
        return {"candidate_id": self.candidate_id, "state_id": self.state_id,
                "source_group": self.source_group, "candidate_slot": self.candidate_slot,
                "event_prediction": self.event_prediction,
                "success_probability": self.success_probability, "reliability": self.reliability,
                "repeat_variance_prediction": self.repeat_variance_prediction,
                "uncertainty": self.uncertainty,
                "model_name": self.model_name, "model_version": self.model_version}


def compare_predictions(left: Prediction, right: Prediction, *, threshold: float = .10,
                        hold_threshold: float = 3.0) -> dict[str, Any]:
    differences = {}
    for event in ("E_contact", "E_lift", "E_hold", "E_drop"):
        delta = left.event_prediction[event] - right.event_prediction[event]
        preference_delta = EVENT_DIRECTIONS[event] * delta
        limit = hold_threshold if event == "E_hold" else threshold
        differences[event] = {"delta_A_minus_B": float(delta), "preference_delta_A_minus_B": float(preference_delta),
                             "threshold": limit,
                             "event_direction": "A_higher" if delta > limit else
                             ("B_higher" if delta < -limit else "no_clear_difference"),
                             "preference_direction": "A_favorable" if preference_delta > limit else
                             ("B_favorable" if preference_delta < -limit else "no_clear_difference")}
    success_delta = left.success_probability - right.success_probability
    return {"probability_threshold": threshold, "events": differences,
            "success_direction": "A_higher" if success_delta > threshold else ("B_higher" if success_delta < -threshold else "no_clear_difference")}


class Predictor(Protocol):
    name: str
    version: str
    def predict(self, preexecution: dict[str, Any]) -> Prediction: ...


def _probability(value: float) -> float:
    return float(np.clip(value, .001, .999))


class DeterministicFakePredictor:
    name = "deterministic_fake"
    version = "1"

    def __init__(self, seed: int = 195): self.seed = int(seed)

    def predict(self, preexecution: dict[str, Any]) -> Prediction:
        required = {"source_group", "state_id", "task", "candidate_id", "candidate_slot",
                    "action", "model_input"}
        if set(preexecution) != required: raise ContractError("predictor input schema mismatch")
        ensure_preexecution_input(preexecution["model_input"])
        action = np.asarray(preexecution["action"], dtype=np.float64)
        if action.shape != (16, 7) or not np.isfinite(action).all(): raise ContractError("predictor received invalid action")
        digest = hashlib.sha256((json.dumps([preexecution['model_input'], preexecution['action'], self.seed], sort_keys=True)).encode()).digest()
        jitter = int.from_bytes(digest[:8], "big") / 2**64
        grip, lift = float(action[:, 6].mean()), float(action[:, 2].mean())
        contact = _probability(.50 + .25 * grip + .10 * jitter)
        lifted = _probability(.50 + .25 * lift + .05 * (jitter - .5))
        hold = _probability(.50 + .20 * grip - .05 * abs(lift))
        drop = _probability(.30 - .18 * grip + .05 * (1 - lifted))
        success = _probability(.25 * contact + .35 * lifted + .30 * hold + .10 * (1 - drop))
        repeat_variance = float(np.clip(success * (1 - success) * .8, 0, .25))
        uncertainty = {key: float(abs(value - .5) * 2) for key, value in
                       {"E_contact": contact, "E_lift": lifted, "E_hold": hold, "E_drop": drop}.items()}
        return Prediction(preexecution["candidate_id"], preexecution["state_id"], preexecution["source_group"],
                          preexecution["candidate_slot"],
                          {"E_contact": contact, "E_lift": lifted, "E_hold": float(8 * hold), "E_drop": drop},
                          success, float(1 - repeat_variance), repeat_variance, uncertainty,
                          self.name, self.version)


def predict_records(records: list[Record], predictor: Predictor, *, protocol_hash: str,
                    input_file_sha256: str) -> list[dict[str, Any]]:
    if not protocol_hash or len(protocol_hash) != 64 or not input_file_sha256 or len(input_file_sha256) != 64:
        raise ContractError("prediction requires SHA-256 protocol and input bindings")
    by_candidate = {}
    for record in records:
        if record.success is not None or record.events is not None or "outcome" in record.raw:
            raise ContractError("prediction API accepts pre-execution records only")
        previous = by_candidate.get(record.candidate_key)
        current = sha256(record_to_preexecution(record))
        if previous is not None and previous != current: raise ContractError("candidate preexecution input changes across repeats")
        by_candidate[record.candidate_key] = current
    unique_records = {}
    for record in records: unique_records.setdefault(record.candidate_key, record)
    state_groups = {(row.source_group,row.state_id):row.task for row in records}
    if any(len({row.model_input['language'] for row in records if (row.source_group,row.state_id)==state}) != 1 for state in state_groups):
        raise ContractError('language changes within a frozen state')
    code_hash = package_code_sha256()
    predictions = []
    predictions_by_state = {}
    for candidate_key, record in sorted(unique_records.items()):
        pre = record_to_preexecution(record)
        prediction = predictor.predict(pre).as_dict()
        expected_identity = {"candidate_id": record.candidate_id, "state_id": record.state_id,
                             "source_group": record.source_group, "candidate_slot": record.candidate_slot}
        if any(prediction.get(key) != value for key, value in expected_identity.items()):
            raise ContractError(f"predictor changed record identity: {candidate_key}")
        if set(prediction["event_prediction"]) != set(EVENTS):
            raise ContractError("predictor event schema mismatch")
        probabilities = [prediction["success_probability"], prediction["reliability"],
                         prediction["repeat_variance_prediction"]]
        event_probabilities = [value for name, value in prediction["event_prediction"].items() if name != "E_hold"]
        if (not np.isfinite(probabilities + event_probabilities + [prediction["event_prediction"]["E_hold"]]).all()
                or not all(0 <= value <= 1 for value in probabilities + event_probabilities)):
            raise ContractError("predictor returned invalid probability values")
        if prediction["event_prediction"]["E_hold"] < 0:
            raise ContractError("predictor returned invalid E_hold")
        item = {"schema_version": "preexecution_prediction_v1",
                            "prediction_id": sha256([protocol_hash, input_file_sha256, list(candidate_key),
                                                      predictor.name, predictor.version, code_hash]),
                            "candidate_key": list(candidate_key), "input_sha256": sha256(pre),
                            "prediction": prediction, "protocol_sha256": protocol_hash,
                            "input_file_sha256": input_file_sha256, "model_version": predictor.version,
                            "code_version": __version__, "code_sha256": code_hash,
                            "prediction_created_ns": time.time_ns(), "outcome_seen": False,
                            "pairwise_differences": []}
        predictions_by_state.setdefault(tuple(candidate_key[:2]), []).append(item)
        predictions.append(item)
    for members in predictions_by_state.values():
        members.sort(key=lambda item: item["prediction"]["candidate_slot"])
        slots = {item["prediction"]["candidate_slot"] for item in members}
        if len(members) < 2 or not {0, 1} <= slots:
            raise ContractError("pairwise difference prediction requires A/B slots 0/1")
        slot_map = {item["prediction"]["candidate_slot"]: item for item in members}
        pair = [Prediction(**slot_map[0]["prediction"]), Prediction(**slot_map[1]["prediction"])]
        for item in members:
            current = Prediction(**item["prediction"])
            item["pairwise_differences"] = []
            for other in members:
                if other is item:
                    continue
                other_prediction = Prediction(**other["prediction"])
                item["pairwise_differences"].append({
                    "candidate_id": other_prediction.candidate_id,
                    "slot_left": current.candidate_slot, "slot_right": other_prediction.candidate_slot,
                    "A_candidate_id": pair[0].candidate_id, "B_candidate_id": pair[1].candidate_id,
                    "A_vs_B": compare_predictions(pair[0], pair[1]),
                    "candidate_vs_other": compare_predictions(current, other_prediction)})
            item["output_sha256"] = sha256({"prediction": item["prediction"],
                                              "pairwise_differences": item["pairwise_differences"]})
            item["record_sha256"] = sha256({key: value for key, value in item.items() if key != "record_sha256"})
    return predictions
