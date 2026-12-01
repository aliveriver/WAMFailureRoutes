import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import h5py
import numpy as np

from experiments.paired_action_hypotheses_v1 import trials
from experiments.paired_action_hypotheses_v1.core import ContractError, file_sha256, package_code_sha256, sha256, validate_record
from experiments.paired_action_hypotheses_v1.ledger import bind_candidates, freeze_prediction_rows
from experiments.paired_action_hypotheses_v1.models import DeterministicFakePredictor, predict_records
from experiments.paired_action_hypotheses_v1.synthetic import make_records, without_outcomes


def pre_record():
    rows = make_records(sources=1, states_per_source=1, candidates=1, repeats=1)
    return validate_record(without_outcomes(rows)[0])


class ScoreRepairTests(unittest.TestCase):
    def test_verified_hdf5_separates_outcome_from_displacement_evidence(self):
        origin = pre_record()
        trial = trials.cell(origin.source_group, origin.state_id, 'pool0', origin.candidate_id, origin.action.tolist(), 0)
        state = {'decision_step': 204, 'rest_z': 0., 'candidates': [{'reference': 'reference.h5'}]}
        contacts = np.zeros((17, 2), dtype=bool); contacts[1:4] = True
        heights = np.zeros(17); heights[1:4] = .04
        eef = np.zeros((17, 3)); eef[16, 1] = .05
        success = np.zeros(16, dtype=bool); success[-1] = True
        with tempfile.TemporaryDirectory() as temporary:
            run = Path(temporary); raw = run/'trial.h5'; plan_hash = 'a'*64
            with h5py.File(run/'reference.h5', 'w') as reference:
                reference['truth/sim_state'] = [[1.]]
                reference['truth/finger_contacts'] = contacts[:1]
                reference['truth/object_pose'] = [[0., 0., heights[0]]]
            with h5py.File(raw, 'w') as handle:
                handle.attrs['identity'] = json.dumps({key: value for key, value in trial.items() if key != 'action'} | {'plan': plan_hash})
                handle.attrs['queries'] = '[]'
                handle.attrs['first_step_ns'] = 2; handle.attrs['observed_at_ns'] = 3
                handle['start/sim_state'] = [1.]
                handle['actions/full_executed'] = origin.action
                for key, value in {'object_z': heights, 'finger_contacts': contacts, 'success': success,
                                   'robot_eef_pos': eef, 'robot_base_to_world_rotation': np.eye(3)}.items():
                    handle['truth/'+key] = value
            raw.with_suffix('.json').write_text(json.dumps({'sha256': file_sha256(raw), 'bytes': raw.stat().st_size}))
            with patch.object(trials, 'CHAIN', run):
                outcome, pose, queries = trials.verify_raw(raw, trial, state, 1, plan_hash, run)
            self.assertEqual(outcome, {'success': True, 'events': {'E_contact': 1, 'E_lift': 1, 'E_hold': 3, 'E_drop': 0}, 'observed_at_ns': 3})
            self.assertTrue(validate_record(origin.raw | {'outcome': outcome}, require_outcome=True).success)
            self.assertEqual(pose, {'eef_position_start_m': [0., 0., 0.], 'eef_position_step16_m': [0., .05, 0.],
                                    'robot_base_to_world_rotation': np.eye(3).tolist()})
            self.assertEqual(queries, [])
            with self.assertRaises(ContractError):
                validate_record(origin.raw | {'outcome': outcome | pose}, require_outcome=True)

    def test_old_freeze_is_admitted_only_for_pinned_score(self):
        with tempfile.TemporaryDirectory() as temporary:
            run = Path(temporary).resolve(); payload = run/'sealed'; payload.write_bytes(b'original')
            plan = {'code_sha256': trials.SCORE_REPAIR_PRODUCER, 'protocol_sha256': file_sha256(trials.PROTOCOL),
                    'files': {'sealed': file_sha256(payload)}, 'cells': []}
            frozen = run/'frozen_trials.json'; frozen.write_text(json.dumps(plan))
            with patch.object(trials, 'SCORE_REPAIR_RUN', run), patch.object(trials, 'SCORE_REPAIR_PLAN', file_sha256(frozen)):
                self.assertEqual(trials.frozen(run, for_score=True), plan)
                with self.assertRaises(ContractError): trials.frozen(run)
                with patch.object(trials, 'package_code_sha256', return_value='f'*64), self.assertRaises(ContractError):
                    trials.frozen(run, for_score=True)
                with patch.object(trials, 'SCORE_REPAIR_RUN', run/'other'), self.assertRaises(ContractError):
                    trials.frozen(run, for_score=True)
                payload.write_bytes(b'changed')
                with self.assertRaises(ContractError): trials.frozen(run, for_score=True)
                payload.write_bytes(b'original')
                frozen.write_text(json.dumps(plan | {'cells': ['different']}))
                with self.assertRaises(ContractError): trials.frozen(run, for_score=True)
            frozen.write_text(json.dumps(plan | {'code_sha256': package_code_sha256()}))
            self.assertEqual(trials.frozen(run), trials.frozen(run, for_score=True))

    def test_predictions_and_candidates_still_require_their_actual_producer(self):
        raw = make_records(sources=1, states_per_source=1, candidates=2, repeats=1)
        records = [validate_record(item) for item in without_outcomes(raw)]
        record = records[0]; producer = trials.SCORE_REPAIR_PRODUCER
        protocol_hash, input_hash = 'a'*64, 'b'*64
        with patch('experiments.paired_action_hypotheses_v1.models.package_code_sha256', return_value=producer):
            predictions = predict_records(records, DeterministicFakePredictor(), protocol_hash=protocol_hash, input_file_sha256=input_hash)
        frozen = predictions[0]; action = record.action.tolist()
        candidate = {'source_group': record.source_group, 'state_id': record.state_id, 'parent_candidate_id': record.candidate_id,
                     'candidate_slot': record.candidate_slot, 'action': action, 'edits': [], 'changed_elements': 0,
                     'action_sha256': sha256(action), 'parent_action_sha256': sha256(action), 'code_sha256': producer,
                     'protocol_sha256': protocol_hash, 'input_file_sha256': input_hash,
                     'provenance': {'prediction_id': frozen['prediction_id'], 'prediction_record_sha256': frozen['record_sha256'],
                                    'prediction_created_ns': frozen['prediction_created_ns']}}
        freeze_prediction_rows(predictions, records, protocol_hash=protocol_hash, input_hash=input_hash, producer_code_sha256=producer)
        bind_candidates([candidate], records, predictions, protocol_hash, input_hash, producer_code_sha256=producer)
        with self.assertRaises(ContractError):
            freeze_prediction_rows(predictions, records, protocol_hash=protocol_hash, input_hash=input_hash)
        with self.assertRaises(ContractError): bind_candidates([candidate], records, predictions, protocol_hash, input_hash)
        with self.assertRaises(ContractError):
            bind_candidates([candidate | {'code_sha256': 'c'*64}], records, predictions, protocol_hash, input_hash, producer_code_sha256=producer)


if __name__ == '__main__':
    unittest.main()
