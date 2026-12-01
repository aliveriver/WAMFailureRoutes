import json
import inspect
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from experiments.paired_action_hypotheses_v1.core import ContractError, load_jsonl, output_path_guard, sha256, validate_record
from experiments.paired_action_hypotheses_v1.generation import generate_candidate, validate_offset_calibration
from experiments.paired_action_hypotheses_v1.ledger import (freeze_candidates_before_outcomes,
    freeze_prediction_rows, freeze_predictions_before_outcomes, verify_candidate_before_outcome,
    verify_prediction_before_outcome)
from experiments.paired_action_hypotheses_v1.models import (
    DeterministicFakePredictor, compare_predictions, predict_records,
)
from experiments.paired_action_hypotheses_v1.split import load_split, make_split, partition_records, save_split
from experiments.paired_action_hypotheses_v1.statistics import (
    _integer_components, cluster_bootstrap, effective_event_family,
    effective_state_count, eligible_holm_stepdown, evaluate_predictions,
    exact_known_answer, holm_stepdown, _eligible_start,
    binary_variance_target, bootstrap_one_sided_pvalue, load_generation_outcomes,
)
from experiments.paired_action_hypotheses_v1.synthetic import make_records, synthetic_offset_calibration


def row(**updates):
    value = {"source_group": "g", "state_id": "s", "task": "t", "candidate_id": "c",
             "candidate_slot": 0, "repeat_id": 0, "action": np.zeros((16, 7)).tolist(),
             "initial_conditions": {"start_contact": 0, "start_lifted": 0, "remaining_horizon": 220},
             "model_input": {"observation": {"proprio": [0]}, "language": "t"},
             "outcome": {"success": True, "events": {"E_contact": 1, "E_lift": 1,
                                                           "E_hold": 3, "E_drop": 0},
                         "observed_at_ns": 1_700_000_000_000_000_000}}
    value.update(updates)
    return value


def records(sources=20, repeats=4):
    return [validate_record(value) for value in make_records(sources=sources, states_per_source=2,
                                                              candidates=3, repeats=repeats)]


def confirmation(records_):
    return {"dataset_id": "new-confirmation", "origin": "newly collected",
            "independent_confirmation": True, "reviewed_by_user": True,
            "input_sha256": "a" * 64}


class ContractTests(unittest.TestCase):
    def test_missing_duplicate_and_invalid_fail_closed(self):
        with self.assertRaises(ContractError): validate_record({})
        with self.assertRaises(ContractError): validate_record(row(action=np.full((16, 7), np.nan).tolist()))
        with self.assertRaises(ContractError): validate_record(row(model_input={"future": 1}))
        with self.assertRaises(ContractError): validate_record(row(outcome={"success": 1, "events": {}}))
        with self.assertRaises(ContractError): validate_record(row(repeat_id=True))
        with self.assertRaises(ContractError): output_path_guard(Path("outputs") / "stage1" / "blocked.json")
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as tmp:
            path = Path(tmp) / "data.jsonl"
            path.write_text(json.dumps(row()) + "\n" + json.dumps(row()) + "\n", encoding="utf8")
            with self.assertRaises(ContractError): load_jsonl(path, require_outcome=True)

    def test_split_is_source_grouped_and_small_data_cannot_confirm(self):
        data = records(sources=20)
        split = make_split(data, input_sha256="a" * 64)
        self.assertEqual(split["status"], "ready")
        parts = partition_records(data, split)
        groups = [{item.source_group for item in values} for values in parts.values()]
        self.assertEqual(sum(map(len, groups)), len(set.union(*groups)))
        too_small = make_split(records(sources=6), input_sha256="a" * 64)
        self.assertEqual(too_small["status"], "ready")
        self.assertEqual(make_split(records(sources=3), input_sha256='a'*64)['status'], 'ready')
        self.assertEqual(make_split(records(sources=2), input_sha256='a'*64)['status'], 'insufficient_development_sources')
        self.assertFalse(too_small["independent_confirmation"])

    def test_confirmation_requires_explicit_review_and_input_hash(self):
        fixture = records(sources=20)
        config = confirmation(fixture)
        with self.assertRaises(ContractError):
            make_split(fixture, confirmation_config=config, input_sha256="a" * 64)
        data = [validate_record({key: value for key, value in item.raw.items()
                                 if key not in {"outcome", "fixture_kind"}}) for item in fixture]
        with self.assertRaises(ContractError):
            make_split(data, confirmation_config=config, input_sha256="b" * 64)
        with self.assertRaises(ContractError): make_split(data, confirmation_config=config, input_sha256='a'*64)
        split = make_split(data, input_sha256='a'*64)
        self.assertFalse(split['independent_confirmation'])
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as tmp:
            path = save_split(split, Path(tmp) / "split.json")
            self.assertEqual(load_split(path, data, input_sha256="a" * 64)["status"], "ready")
            with self.assertRaises(ContractError): load_split(path, data, input_sha256="b" * 64)

    def test_prediction_and_candidate_freeze_ledger_before_outcome(self):
        data = records(sources=3, repeats=2)
        data = [validate_record({key: value for key, value in
                                 (record.raw | {"outcome": record.raw["outcome"] | {
                                     "observed_at_ns": time.time_ns() + 10**12}}).items()
                                 if key != "fixture_kind"}) for record in data]
        unique = {record.candidate_key: record for record in data}
        pre_records = list(unique.values())
        pre_hash = "a" * 64; protocol_hash = "b" * 64
        with self.assertRaises(ContractError):
            predict_records(data, DeterministicFakePredictor(), protocol_hash=protocol_hash,
                            input_file_sha256=pre_hash)
        pre_records = [validate_record({key: value for key, value in record.raw.items() if key != "outcome"})
                       for record in pre_records]
        predictions = predict_records(pre_records, DeterministicFakePredictor(), protocol_hash=protocol_hash,
                                      input_file_sha256=pre_hash)
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as temporary:
            root = Path(temporary)
            prediction_path = root / "predictions.jsonl"
            prediction_ledger = Path(str(prediction_path) + ".ledger.jsonl")
            freeze_predictions_before_outcomes(predictions, prediction_path, prediction_ledger)
            verify_prediction_before_outcome(predictions, prediction_ledger, data)
            prediction_index = {tuple(item["candidate_key"]): item for item in predictions}
            calibration = synthetic_offset_calibration()
            candidates = []
            for key, record in unique.items():
                if record.candidate_slot != 0:
                    continue
                for method in ("event_repair", "blind_offset", "random_edit", "native", "unchanged"):
                    candidate = generate_candidate(
                        {"source_group": record.source_group, "state_id": record.state_id, "task": record.task,
                         "candidate_id": record.candidate_id, "candidate_slot": record.candidate_slot,
                         "action": record.action.tolist(),
                         "model_input": record.model_input},
                        __import__("experiments.paired_action_hypotheses_v1.models", fromlist=["Prediction"]).Prediction(
                            **prediction_index[key]["prediction"]),
                        method=method, candidate_slot=record.candidate_slot, protocol_sha256=protocol_hash,
                        input_file_sha256=pre_hash,
                        blind_offset_calibration=calibration if method == "blind_offset" else None)
                    value = candidate.as_dict()
                    value["provenance"] = {"prediction_id": prediction_index[key]["prediction_id"],
                                            "prediction_record_sha256": prediction_index[key]["record_sha256"],
                                            "prediction_created_ns": prediction_index[key]["prediction_created_ns"]}
                    value["record_sha256"] = sha256(value)
                    candidates.append(value)
            candidate_path = root / "candidates.jsonl"
            candidate_ledger = Path(str(candidate_path) + ".ledger.jsonl")
            freeze_candidates_before_outcomes(candidates, candidate_path, candidate_ledger)
            with self.assertRaises(ContractError):
                verify_candidate_before_outcome(
                    candidates, [{"generated_candidate_id": candidates[0]["candidate_id"],
                                  "observed_at_ns": 1}], candidate_ledger)
            verify_candidate_before_outcome(
                candidates, [{"generated_candidate_id": candidate["candidate_id"],
                              "observed_at_ns": 1_700_000_000_000_000_000}
                             for candidate in candidates], candidate_ledger, require_real_time=False)

    def test_generation_results_require_all_methods_and_equal_coverage(self):
        from experiments.paired_action_hypotheses_v1.statistics import compare_generation_methods
        names = {"event_repair", "blind_offset", "random_edit", "native", "unchanged"}
        payload = {name: [{"source_group": f"g{i}", "state_id": "s", "repeat_id": 0,
                           "success": bool(i % 2)}
                          for i in range(3)] for name in names}
        result = compare_generation_methods(payload)
        self.assertEqual(result["event_repair"]["source_groups"], 3)
        self.assertEqual(result["paired_comparisons"]["native"]["event_repair"]["source_groups"], 3)
        with self.assertRaises(ContractError):
            compare_generation_methods({name: rows for name, rows in payload.items() if name != "native"})

    def test_generation_repeat_subset_requires_complete_declared_grid(self):
        methods = ("event_repair", "blind_offset", "random_edit", "native", "unchanged")
        candidates = []
        for method in methods:
            candidate = {"candidate_id": method, "method": method, "source_group": "g",
                         "state_id": "s", "action": np.zeros((16, 7)).tolist(),
                         "action_sha256": sha256(np.zeros((16, 7)).tolist()),
                         "changed_elements": 0, "changed_dimensions": [], "edits": [],
                         "prediction_only": True, "provenance": {"prediction_record_sha256": "a" * 64}}
            candidate["record_sha256"] = sha256(candidate)
            candidates.append(candidate)
        outcomes = [{"generated_candidate_id": candidate["candidate_id"], "source_group": "g",
                     "state_id": "s", "repeat_id": repeat, "success": bool(repeat % 2),
                     "observed_at_ns": 1_700_000_000_000_000_000 + repeat}
                    for candidate in candidates for repeat in range(4)]
        subset = load_generation_outcomes(outcomes, candidates, repeat_ids={2, 3},
                                          available_repeat_ids={0, 1, 2, 3},
                                          expected_source_states={("g", "s")})
        self.assertEqual({row["repeat_id"] for row in subset["event_repair"]}, {2, 3})
        with self.assertRaises(ContractError):
            load_generation_outcomes(outcomes + [outcomes[0] | {"repeat_id": 4}], candidates,
                                     repeat_ids={2, 3}, available_repeat_ids={0, 1, 2, 3})
        with self.assertRaises(ContractError):
            load_generation_outcomes(outcomes + [outcomes[0]], candidates,
                                     repeat_ids={2, 3}, available_repeat_ids={0, 1, 2, 3})

    def test_server_trial_grid_has_frozen_448_cells(self):
        from experiments.paired_action_hypotheses_v1.trials import ARMS, make_trial_grid
        test_groups = [f"g{i}" for i in range(8)]
        assignments = {f"g{i}": "test" if i < 8 else "train" for i in range(41)}
        states = [(group, f"{group}_s{index}") for group in test_groups[:6] for index in range(2)]
        states += [(group, f"{group}_s0") for group in test_groups[6:]]
        pre = []
        candidates = []
        action = np.zeros((16, 7))
        for group, state in states:
            for slot in range(3):
                pre.append(SimpleNamespace(source_group=group, state_id=state, candidate_slot=slot,
                                           candidate_id=f"{group}_{state}_pool{slot}", repeat_id=0, action=action))
            for method in ARMS:
                candidates.append({"source_group": group, "state_id": state, "method": method,
                                   "candidate_id": f"{group}_{state}_{method}", "action": action.tolist()})
        grid = make_trial_grid(pre, {"assignments": assignments}, candidates)
        self.assertEqual(len(grid), 448)
        self.assertEqual(len({row["id"] for row in grid}), 448)
        self.assertEqual({row["arm"] for row in grid}, {"pool0", "pool1", "pool2", *ARMS})

    def test_server_phase_checks_sealed_protocol_hash(self):
        from unittest.mock import patch
        from experiments.paired_action_hypotheses_v1 import server
        from experiments.paired_action_hypotheses_v1.core import file_sha256, package_code_sha256

        with tempfile.TemporaryDirectory(dir=Path.cwd()) as temporary:
            root = Path(temporary)
            names = ("references.json", "preexecution.jsonl", "split.json", "training.jsonl",
                     "calibration.json", "budget.json", "cpu_replay_analysis.json")
            for name in names:
                (root / name).write_text(name, encoding="utf-8")
            release = root / "protocol.json"
            release.write_text('{"version":1}\n', encoding="utf-8")
            analysis = root / "cpu_replay_analysis.json"
            analysis.write_text(json.dumps({"status": "development_historical_replay"}), encoding="utf-8")
            seal = {"files": {name: file_sha256(root / name) for name in names},
                    "code_sha256": package_code_sha256(), "protocol_sha256": file_sha256(release)}
            (root / "preparation_seal.json").write_text(json.dumps(seal), encoding="utf-8")
            with patch.object(server, "PROTOCOL", release):
                replay_seal = {"analysis_sha256": file_sha256(analysis), "code_sha256": package_code_sha256(),
                               "protocol_sha256": file_sha256(release)}
                (root / "cpu_replay_seal.json").write_text(json.dumps(replay_seal), encoding="utf-8")
                server.phase_inputs(root, "forecast")
                analysis.write_text('{"status":"not_a_real_replay"}', encoding="utf-8")
                with self.assertRaises(ContractError):
                    server.phase_inputs(root, "forecast")
                analysis.write_text(json.dumps({"status": "development_historical_replay"}), encoding="utf-8")
                release.write_text('{"version":2}\n', encoding="utf-8")
                with self.assertRaises(ContractError):
                    server.phase_inputs(root, "forecast")

    def test_incomplete_server_attempt_cannot_be_retried(self):
        from experiments.paired_action_hypotheses_v1.server import completed_attempts

        with tempfile.TemporaryDirectory(dir=Path.cwd()) as temporary:
            attempt = Path(temporary) / "attempts" / "001_forecast"
            attempt.mkdir(parents=True)
            (attempt / "closed.json").write_text(json.dumps({"phase": "forecast", "completed": False}),
                                                  encoding="utf-8")
            with self.assertRaises(ContractError):
                completed_attempts(Path(temporary))

    def test_gpu_budget_accumulates_across_new_run_directories(self):
        from unittest.mock import patch
        from experiments.paired_action_hypotheses_v1.server import total_charged_gpu_seconds

        with tempfile.TemporaryDirectory(dir=Path.cwd()) as temporary:
            root = Path(temporary)
            for name, seconds in (("paired_first", 3600), ("paired_retry", 7200), ("unrelated", 50000)):
                attempt = root / name / "attempts" / "001_forecast"
                attempt.mkdir(parents=True)
                (attempt / "closed.json").write_text(json.dumps({"charged_seconds": seconds}), encoding="utf-8")
            with patch("experiments.paired_action_hypotheses_v1.server.RUNS", root):
                self.assertEqual(total_charged_gpu_seconds(), 10800)

    def test_supervised_phase_detects_input_mutation(self):
        from experiments.paired_action_hypotheses_v1.server import inputs_unchanged
        from experiments.paired_action_hypotheses_v1.core import file_sha256

        with tempfile.TemporaryDirectory(dir=Path.cwd()) as temporary:
            root = Path(temporary)
            artifact = root / "preexecution.jsonl"
            artifact.write_text("frozen", encoding="utf-8")
            inputs = {artifact.name: file_sha256(artifact), "release_protocol_sha256": "a" * 64}
            self.assertTrue(inputs_unchanged(root, inputs))
            artifact.write_text("mutated", encoding="utf-8")
            self.assertFalse(inputs_unchanged(root, inputs))

    def test_package_code_digest_changes_when_nested_test_changes(self):
        from experiments.paired_action_hypotheses_v1.core import package_code_sha256
        from unittest.mock import patch

        package = Path(__file__).parents[1]
        original = package / "_digest_probe.py"
        original.write_text("VALUE = 1\n", encoding="utf-8")
        try:
            with patch("experiments.paired_action_hypotheses_v1.core.__file__", str(package / "core.py")):
                first = package_code_sha256()
                original.write_text("VALUE = 2\n", encoding="utf-8")
                second = package_code_sha256()
            self.assertNotEqual(first, second)
        finally:
            original.unlink(missing_ok=True)

    def test_binary_variance_target_is_unbiased_across_repeat_counts(self):
        self.assertEqual(binary_variance_target([False, True]), .5)
        self.assertAlmostEqual(binary_variance_target([False, False, True, True]), 1 / 3)
        with self.assertRaises(ContractError):
            binary_variance_target([True])

    def test_event_difference_thresholds_match_reviewed_protocol(self):
        from experiments.paired_action_hypotheses_v1.models import compare_predictions
        from experiments.paired_action_hypotheses_v1.statistics import pair_difference_metrics

        protocol = json.loads((Path(__file__).parents[1] / "protocol.json").read_bytes())
        thresholds = protocol["statistics"]
        self.assertEqual(inspect.signature(compare_predictions).parameters["threshold"].default,
                         thresholds["event_difference_threshold_probability"])
        self.assertEqual(inspect.signature(compare_predictions).parameters["hold_threshold"].default,
                         thresholds["event_difference_threshold_E_hold_frames"])
        self.assertEqual(inspect.signature(pair_difference_metrics).parameters["probability_threshold"].default,
                         thresholds["event_difference_threshold_probability"])
        self.assertEqual(inspect.signature(pair_difference_metrics).parameters["hold_threshold"].default,
                         thresholds["event_difference_threshold_E_hold_frames"])

    def test_historical_event_extraction_semantics(self):
        from experiments.paired_action_hypotheses_v1.historical import measured

        contacts = np.zeros((10, 2), dtype=bool)
        contacts[1:4] = True
        heights = np.asarray([1.0, 1.08, 1.08, 1.08, 1.08, 1.075, 1.07, 1.065, 1.06, 1.055])
        actions = np.zeros((9, 7), dtype=float)
        actions[:, 6] = 1.0
        result = measured(contacts, heights, actions, np.zeros(9, dtype=bool), 1.0, 9)
        self.assertEqual(result["events"], {"E_contact": 1, "E_lift": 1, "E_hold": 3, "E_drop": 1})
        self.assertFalse(result["success"])

        rising_heights = np.asarray([1.0, 1.08, 1.08, 1.08, 1.06, 1.065, 1.07, 1.075, 1.08, 1.085])
        frozen_range_rule = measured(contacts, rising_heights, actions, np.zeros(9, dtype=bool), 1.0, 9)
        self.assertEqual(frozen_range_rule["events"]["E_drop"], 1)

    def test_prediction_is_preexecution_and_hash_frozen(self):
        data = records(sources=2, repeats=1)
        pre = [validate_record({key: value for key, value in record.raw.items() if key != "outcome"}) for record in data]
        predictions = predict_records(pre, DeterministicFakePredictor(), protocol_hash="p" * 64,
                                      input_file_sha256="i" * 64)
        unique = {record.candidate_key: record for record in data}
        self.assertEqual(len(predictions), len(unique))
        self.assertTrue(all(item["outcome_seen"] is False for item in predictions))
        freeze_prediction_rows(predictions, list(unique.values()), protocol_hash="p" * 64, input_hash="i" * 64)
        changed = json.loads(json.dumps(predictions))
        changed[0]["prediction"]["success_probability"] = .99
        with self.assertRaises(ContractError):
            freeze_prediction_rows(changed, list(unique.values()), protocol_hash="p" * 64, input_hash="i" * 64)

    def test_prediction_pair_differences_and_no_future_label_interface(self):
        record = validate_record(row())
        pre = {"source_group": record.source_group, "state_id": record.state_id, "task": record.task,
               "candidate_id": record.candidate_id, "candidate_slot": record.candidate_slot,
               "action": record.action.tolist(), "model_input": record.model_input}
        fake = DeterministicFakePredictor()
        with self.assertRaises(ContractError): fake.predict(pre | {"success": True})
        pair = compare_predictions(fake.predict(pre), fake.predict(pre))
        self.assertEqual(pair["events"]["E_contact"]["event_direction"], "no_clear_difference")
        from experiments.paired_action_hypotheses_v1.models import Prediction
        base = fake.predict(pre)
        better_contact = Prediction(**(base.as_dict() | {"event_prediction": base.event_prediction | {"E_contact": .9}}))
        pair = compare_predictions(better_contact, base)
        self.assertEqual(pair["events"]["E_contact"]["event_direction"], "A_higher")
        worse_drop = Prediction(**(base.as_dict() | {"event_prediction": base.event_prediction | {"E_drop": .9}}))
        pair = compare_predictions(worse_drop, base)
        self.assertEqual(pair["events"]["E_drop"]["event_direction"], "A_higher")
        self.assertEqual(pair["events"]["E_drop"]["preference_direction"], "B_favorable")
        from experiments.paired_action_hypotheses_v1.statistics import evaluate_predictions
        with self.assertRaises(ContractError):
            evaluate_predictions([record], [], evaluation_repeats={0}, selection_repeat_ids={0})

    def test_generation_bounds_seed_and_frozen_parent(self):
        record = validate_record(row())
        pre = {"source_group": record.source_group, "state_id": record.state_id, "task": record.task,
               "candidate_id": record.candidate_id, "candidate_slot": record.candidate_slot,
               "action": record.action.tolist(), "model_input": record.model_input}
        prediction = DeterministicFakePredictor().predict(pre)
        args = {"candidate_slot": 0, "protocol_sha256": "p" * 64, "input_file_sha256": "i" * 64}
        first = generate_candidate(pre, prediction, method="random_edit", seed=7, **args)
        second = generate_candidate(pre, prediction, method="random_edit", seed=7, **args)
        np.testing.assert_array_equal(first.action, second.action)
        self.assertLessEqual(first.changed_elements, 32)
        self.assertTrue(np.isfinite(first.action).all())
        with self.assertRaises(ContractError): generate_candidate(pre, prediction, method="bad", **args)
        with self.assertRaises(ContractError):
            generate_candidate(pre, prediction, method="blind_offset", blind_offset_calibration=None, **args)
        calibration = synthetic_offset_calibration()
        self.assertEqual(validate_offset_calibration(calibration), calibration["sha256"])
        offset = generate_candidate(pre, prediction, method="blind_offset", seed=7,
                                    blind_offset_calibration=calibration, **args)
        self.assertEqual(offset.calibration_sha256, calibration["sha256"])
        self.assertLessEqual(offset.changed_elements, 16)
        invalid_prediction = __import__("dataclasses").replace(
            prediction, event_prediction=prediction.event_prediction | {"E_contact": float("nan")})
        with self.assertRaises(ContractError):
            generate_candidate(pre, invalid_prediction, method="event_repair", **args)

    def test_exact_zero_positive_negative_and_valid_state_boundary(self):
        answers = exact_known_answer()
        self.assertEqual(answers, {"zero_sign": 0, "single_cell_sign": 0,
                                   "positive_sign": 1, "negative_sign": -1})
        zero = np.zeros((3, 4), dtype=np.int64)
        one = zero.copy(); one[0, 0] = 1
        self.assertEqual(_integer_components(zero)[2], 0)
        self.assertEqual(_integer_components(one)[2], 0)
        marginal = np.asarray([[0, 0, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=np.int64)
        self.assertEqual(_integer_components(marginal)[2], -1)
        positive = np.asarray([[0, 0, 0, 0], [1, 1, 1, 1], [1, 1, 1, 1]])
        self.assertEqual(_integer_components(positive)[2], 1)
        matrices = {"E_contact": [positive] * 9}
        self.assertEqual(effective_state_count(matrices)["E_contact"], 9)
        nine = effective_event_family({"E_contact": [positive] * 9})
        self.assertEqual(nine["E_contact"]["effective_states"], 9)
        self.assertFalse(nine["E_contact"]["eligible"])
        matrices["E_contact"].append(positive)
        self.assertEqual(effective_state_count(matrices)["E_contact"], 10)
        ten = effective_event_family({"E_contact": [positive] * 10})
        self.assertTrue(ten["E_contact"]["eligible"])

    def test_event_eligibility_base_rates_continuous_and_drop_joint(self):
        positive = np.asarray([[0, 0, 0, 0], [1, 1, 1, 1], [1, 1, 1, 1]])
        zeros = np.zeros((3, 4), dtype=int)
        hold = np.asarray([[0, 0, 0, 0], [1, 1, 1, 1], [2, 2, 2, 2]])
        family = effective_event_family({"E_contact": [positive] * 10, "E_lift": [positive] * 10,
                                         "E_drop": [zeros] * 10, "E_hold": [hold] * 10},
                                        state_masks={"E_drop": [True] * 10})
        self.assertTrue(family["E_contact"]["eligible"])
        self.assertFalse(family["E_drop"]["eligible"])
        self.assertTrue(family["E_hold"]["eligible"])
        self.assertEqual(family["E_drop"]["base_rate"], 0.0)
        family = effective_event_family({"E_lift": [positive] * 10, "E_drop": [positive] * 10},
                                        state_masks={"E_drop": [True] * 10})
        self.assertEqual(family["E_drop"]["base_rate"], 8 / 12)
        starts_lifted = np.zeros((3, 4), dtype=int)
        masks = {"E_drop": [True, False]}
        masked = effective_event_family({"E_lift": [positive, positive],
                                         "E_drop": [positive, starts_lifted]},
                                        state_masks=masks)
        self.assertEqual(masked["E_drop"]["base_rate"], 8 / 12)
        self.assertEqual(masked["E_drop"]["states_expected"], 1)
        with self.assertRaises(ContractError):
            effective_event_family({"E_lift": [positive] * 10, "E_drop": [positive] * 10})
        # Zero matrices have exact zero effective states despite float cancellation.
        family = effective_event_family({"E_contact": [zeros] * 10})
        self.assertEqual(family["E_contact"]["effective_states"], 0)

    def test_frozen_start_masks_keep_drop_and_hold(self):
        record = validate_record(row(initial_conditions={"start_contact": 0, "start_lifted": 1,
                                                         "remaining_horizon": 220}))
        self.assertTrue(_eligible_start(record, "E_drop"))
        self.assertTrue(_eligible_start(record, "E_hold"))
        self.assertFalse(_eligible_start(record, "E_lift"))
        self.assertFalse(_eligible_start(validate_record(row(initial_conditions={"start_contact": 1,
                                                                                  "start_lifted": 0,
                                                                                  "remaining_horizon": 220})),
                                          "E_contact"))

    def test_bootstrap_p_value_uses_same_draws_and_zero_floor(self):
        self.assertEqual(bootstrap_one_sided_pvalue([1.0, 2.0, 3.0]), .25)
        self.assertEqual(bootstrap_one_sided_pvalue([0.0, 1.0, 2.0]), 1 / 3)

    def test_holm_family_excludes_ineligible_and_stepdown_order(self):
        eligibility = {"contact": {"eligible": True}, "drop": {"eligible": False},
                       "hold": {"eligible": True}}
        result = eligible_holm_stepdown({"contact": .001, "hold": .04, "drop": .0001},
                                        {"contact": (.1, .2), "hold": (.01, .2), "drop": (.2, .3)},
                                        eligibility)
        self.assertEqual(result["family"], ["contact", "hold"])
        self.assertNotIn("drop", result["tests"])
        basic = holm_stepdown({"a": .001, "b": .04, "c": .049},
                              {"a": (.1, .2), "b": (.01, .2), "c": (.01, .2)})
        self.assertEqual(basic["order"][0], "a")
        self.assertEqual(basic["tests"]["c"]["status"], "blocked_by_previous")

    def test_selection_and_evaluation_repeat_columns_are_disjoint(self):
        data = [validate_record(value, require_outcome=True) for value in make_records(sources=20, states_per_source=1,
                                                                                       candidates=3, repeats=4)]
        pre = [validate_record({key: value for key, value in value.items() if key != "outcome"}) for value in make_records(
            sources=20, states_per_source=1, candidates=3, repeats=4)]
        predictions = predict_records(pre, DeterministicFakePredictor(), protocol_hash="p" * 64,
                                       input_file_sha256="i" * 64)
        result = evaluate_predictions(data, predictions, evaluation_repeats={2, 3},
                                      selection_repeat_ids={0, 1})
        self.assertIn("direct_success_labels", result["selection"])
        with self.assertRaises(ContractError):
            evaluate_predictions(data, predictions, evaluation_repeats={0, 1}, selection_repeat_ids={0, 1})

    def test_selection_ties_use_uniform_expected_outcome(self):
        from experiments.paired_action_hypotheses_v1.statistics import selection_comparison

        data = records(sources=3, repeats=4)
        predictions = {}
        for record in data:
            predictions[record.candidate_key] = {
                "event_prediction": {"E_contact": .5, "E_lift": .5, "E_hold": 4.0, "E_drop": .5},
                "success_probability": .5, "repeat_variance_prediction": .1,
            }
        result = selection_comparison(data, predictions, evaluation_repeats={2, 3}, selection_repeats={0, 1})
        for method in ("event_E_contact", "event_E_lift", "event_E_hold", "event_E_drop", "success_prediction"):
            self.assertEqual(result[method]["values"], result["random"]["values"])

    def test_bootstrap_resamples_source_clusters(self):
        groups = ["a", "a", "b", "b", "c", "c"]
        values = np.asarray([1, 1, 0, 0, 0, 0], dtype=float)
        draws = cluster_bootstrap(groups, values, lambda sample: float(np.mean(sample)), n=100, seed=4)
        unique = np.unique(groups)
        members = {group: np.flatnonzero(np.asarray(groups) == group) for group in unique}
        rng = np.random.default_rng(4)
        expected = []
        for _ in range(100):
            selected = rng.choice(unique, len(unique), replace=True)
            indices = np.concatenate([members[group] for group in selected])
            expected.append(float(np.mean(values[indices])))
        np.testing.assert_array_equal(draws, expected)
        row_bootstrap = np.random.default_rng(4).choice(values, size=(100, len(values)), replace=True).mean(axis=1)
        self.assertFalse(np.array_equal(draws, row_bootstrap))
        self.assertEqual(len(draws), 100)


if __name__ == "__main__":
    unittest.main()
