import json
import tempfile
import unittest
from pathlib import Path

from experiments.paired_action_hypotheses_v1.core import load_jsonl
from experiments.paired_action_hypotheses_v1.ledger import freeze_prediction_rows
from experiments.paired_action_hypotheses_v1.models import DeterministicFakePredictor, predict_records
from experiments.paired_action_hypotheses_v1.split import make_split, partition_records
from experiments.paired_action_hypotheses_v1.statistics import evaluate_predictions
from experiments.paired_action_hypotheses_v1.synthetic import make_records, write_records, without_outcomes


class EndToEndTests(unittest.TestCase):
    def test_fake_model_complete_synthetic_case_reproducible(self):
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as tmp:
            raw = make_records(sources=30, states_per_source=2, candidates=3, repeats=4)
            outcome_path = write_records(raw, Path(tmp) / "data.jsonl")
            pre_path = write_records(without_outcomes(raw), Path(tmp) / "preexecution.jsonl")
            outcomes = load_jsonl(outcome_path, require_outcome=True)
            pre = load_jsonl(pre_path, pre_only=True)
            split = make_split(pre, input_sha256="a" * 64)
            self.assertEqual(split["status"], "ready")
            partitions = partition_records(outcomes, split)
            predictions = predict_records(pre, DeterministicFakePredictor(seed=195),
                                          protocol_hash="p" * 64, input_file_sha256="i" * 64)
            test_sources = {row.source_group for row in partitions["test"]}
            test_pre = [row for row in pre if row.source_group in test_sources]
            test_predictions = [row for row in predictions if row["candidate_key"][0] in test_sources]
            freeze_prediction_rows(test_predictions, test_pre, protocol_hash="p" * 64,
                                   input_hash="i" * 64)
            result = evaluate_predictions(partitions["test"], test_predictions,
                                          evaluation_repeats={2, 3}, selection_repeat_ids={0, 1})
            self.assertIn("E_contact", result["event_prediction"])
            self.assertIn("oracle", result["selection"])
            self.assertIn("event_E_contact", result["selection"])
            self.assertEqual(result["selection"]["oracle"]["states_used"],
                             result["selection"]["random"]["states_used"])
            serialized = json.dumps(result, sort_keys=True)
            repeated = evaluate_predictions(partitions["test"], test_predictions,
                                            evaluation_repeats={2, 3}, selection_repeat_ids={0, 1})
            self.assertEqual(serialized, json.dumps(repeated, sort_keys=True))


if __name__ == "__main__":
    unittest.main()
