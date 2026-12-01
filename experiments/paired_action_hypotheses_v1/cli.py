"""Fixed, dry-run-first command line entry point."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from .core import ContractError, file_sha256, load_jsonl, output_path_guard, package_code_sha256, read_rows, record_to_preexecution, sha256, validate_grid
from .generation import generate_candidate
from .ledger import (bind_candidates, freeze_candidates_before_outcomes, freeze_prediction_rows, freeze_predictions_before_outcomes,
                     verify_prediction_before_outcome, verify_candidate_before_outcome,
                     write_error_record)
from .models import DeterministicFakePredictor, Prediction, predict_records
from .report import write_report
from .split import load_split, make_split, partition_records, save_split
from .statistics import evaluate_predictions, load_generation_outcomes, compare_generation_methods
from .synthetic import make_records, without_outcomes, write_records
from .protocol import load_protocol


def _write_json(value: dict, path: str | Path) -> Path:
    target = output_path_guard(path)
    target.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    return target


def _repeats(value: str) -> set[int]:
    try:
        parts = [int(item) for item in value.split(",")]; result = set(parts)
    except ValueError as error:
        raise ContractError(f"invalid repeat list: {value}") from error
    if not result or min(result) < 0 or len(parts) != len(result):
        raise ContractError("repeat list must contain non-negative IDs")
    return result


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="paired_action_hypotheses_v1")
    sub = parser.add_subparsers(dest="command", required=True)
    check = sub.add_parser("check-input")
    check.add_argument("--input", required=True); check.add_argument("--output", required=True)
    check.add_argument("--protocol", required=True); check.add_argument("--pre-only", action="store_true")
    check.add_argument("--candidate-count", type=int, default=3); check.add_argument("--repeats", default="0,1,2,3")
    split = sub.add_parser("make-split")
    split.add_argument("--input", required=True); split.add_argument("--output", required=True)
    split.add_argument("--protocol", required=True)
    split.add_argument("--seed", type=int, default=195); split.add_argument("--confirmation-config")
    verify_split = sub.add_parser("verify-split")
    verify_split.add_argument("--input", required=True); verify_split.add_argument("--split", required=True)
    verify_split.add_argument("--protocol", required=True)
    pred = sub.add_parser("predict")
    pred.add_argument("--input", required=True); pred.add_argument("--protocol", required=True)
    pred.add_argument("--output", required=True); pred.add_argument("--seed", type=int, default=195)
    pred.add_argument("--adapter", choices=["cosmos_future_ridge", "current_rgb_ridge", "action_proprio_ridge", "deterministic_fake"], required=True)
    pred.add_argument("--model"); pred.add_argument("--features"); pred.add_argument("--split")
    pred.add_argument("--partition", choices=["all", "train", "test"], default="all")
    pred.add_argument("--synthetic-fixture", action="store_true")
    freeze = sub.add_parser("freeze-candidates")
    freeze.add_argument("--input", required=True); freeze.add_argument("--predictions", required=True)
    freeze.add_argument("--split", required=True)
    freeze.add_argument("--output", required=True); freeze.add_argument("--protocol", required=True)
    freeze.add_argument("--method", choices=["all"], required=True)
    freeze.add_argument("--seed", type=int, default=195); freeze.add_argument("--offset-calibration")
    analyze = sub.add_parser("analyze")
    analyze.add_argument("--input", required=True); analyze.add_argument("--preexecution", required=True)
    analyze.add_argument("--predictions", required=True); analyze.add_argument("--protocol", required=True)
    analyze.add_argument("--split", required=True); analyze.add_argument("--output", required=True)
    analyze.add_argument("--evaluation-repeats", default="2,3"); analyze.add_argument("--selection-repeats", default="0,1")
    analyze.add_argument("--generation-outcomes"); analyze.add_argument("--candidates")
    analyze.add_argument("--development-replay", action="store_true")
    report = sub.add_parser("report"); report.add_argument("--analysis", required=True); report.add_argument("--output", required=True)
    demo = sub.add_parser("synthetic-demo"); demo.add_argument("--output", required=True)
    run_demo = sub.add_parser("synthetic-run"); run_demo.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "check-input":
            protocol, protocol_hash = load_protocol(args.protocol)
            if args.candidate_count != protocol["data"]["candidate_count"]:
                raise ContractError("candidate count differs from frozen protocol")
            if _repeats(args.repeats) != set(protocol["data"]["selection_repeats"] + protocol["data"]["evaluation_repeats"]):
                raise ContractError("repeat grid differs from frozen protocol")
            records = load_jsonl(args.input, require_outcome=not args.pre_only, pre_only=args.pre_only)
            repeats = _repeats(args.repeats)
            validate_grid(records, repeats, args.candidate_count)
            result = {"status": "pass", "analysis_status": "development_analysis", "records": len(records),
                      "source_groups": len({row.source_group for row in records}),
                      "states": len({(row.source_group, row.state_id) for row in records}),
                      "candidates": len({row.candidate_key for row in records}),
                      "input_sha256": file_sha256(args.input), "protocol_sha256": protocol_hash,
                      "code_sha256": package_code_sha256()}
            _write_json(result, args.output); print(json.dumps(result, indent=2)); return 0
        if args.command == "make-split":
            protocol, protocol_hash = load_protocol(args.protocol)
            if args.seed != protocol["split"]["seed"]:
                raise ContractError("split seed differs from frozen protocol")
            records = load_jsonl(args.input, require_outcome=False, pre_only=True)
            validate_grid(records, set(protocol["data"]["selection_repeats"] +
                                        protocol["data"]["evaluation_repeats"]),
                          protocol["data"]["candidate_count"])
            confirmation = json.loads(Path(args.confirmation_config).read_text(encoding="utf-8")) if args.confirmation_config else None
            result = make_split(records, seed=args.seed, confirmation_config=confirmation,
                                input_sha256=file_sha256(args.input), protocol_sha256=protocol_hash)
            save_split(result, args.output); print(json.dumps(result, indent=2)); return 0
        if args.command == "verify-split":
            protocol, protocol_hash = load_protocol(args.protocol)
            records = load_jsonl(args.input, require_outcome=False, pre_only=True)
            validate_grid(records, set(protocol["data"]["selection_repeats"] +
                                       protocol["data"]["evaluation_repeats"]),
                          protocol["data"]["candidate_count"])
            result = load_split(args.split, records, input_sha256=file_sha256(args.input),
                                protocol_sha256=protocol_hash)
            print(json.dumps({"status": result["status"],
                              "analysis_status": result.get("analysis_status"),
                              "source_groups": len(result.get("assignments", {})),
                              "manifest_sha256": result.get("manifest_sha256")}, indent=2))
            return 0
        if args.command == "predict":
            protocol, protocol_hash = load_protocol(args.protocol)
            if args.seed != protocol["prediction"]["seed"]:
                raise ContractError("prediction seed differs from frozen protocol")
            records = load_jsonl(args.input, require_outcome=False, pre_only=True)
            validate_grid(records, set(protocol["data"]["selection_repeats"] +
                                       protocol["data"]["evaluation_repeats"]),
                          protocol["data"]["candidate_count"])
            input_hash = file_sha256(args.input)
            if args.adapter == "deterministic_fake" and (
                    not args.synthetic_fixture or not all(row.raw.get("fixture_kind") == "synthetic_dry_run" for row in records)):
                raise ContractError("deterministic_fake is restricted to explicit synthetic fixtures")
            if args.adapter != "deterministic_fake" and args.partition != "test":
                raise ContractError("fitted-model predictions are restricted to the held-out source partition")
            if args.adapter == "deterministic_fake" and args.partition == "test":
                if not args.split:
                    raise ContractError("test-partition fake predictions require a frozen split")
                allocation = load_split(args.split, records, input_sha256=input_hash,
                                        protocol_sha256=protocol_hash)
                test_groups = {group for group, partition in allocation['assignments'].items()
                               if partition == 'test'}
                selected_records = [row for row in records if row.source_group in test_groups]
                if not selected_records:
                    raise ContractError('held-out fake-prediction partition is empty')
            elif args.adapter == "deterministic_fake":
                selected_records = records
            output = Path(args.output)
            ledger_path = Path(str(output) + ".ledger.jsonl")
            if args.adapter == 'deterministic_fake':
                predictor = DeterministicFakePredictor(args.seed)
            else:
                from .readout import load_predictor
                if not args.split or not args.model or args.synthetic_fixture:
                    raise ContractError('fitted predictions require a frozen split and model')
                allocation = load_split(args.split, records, input_sha256=input_hash, protocol_sha256=protocol_hash)
                predictor = load_predictor(args.model, args.features, args.adapter, allocation, input_hash, protocol_hash)
                test_groups = {group for group, partition in allocation['assignments'].items() if partition == 'test'}
                selected_records = [row for row in records if row.source_group in test_groups]
                if not selected_records:
                    raise ContractError('held-out prediction partition is empty')
            predictions = predict_records(selected_records, predictor,
                                           protocol_hash=protocol_hash, input_file_sha256=input_hash)
            freeze_prediction_rows(predictions, selected_records, protocol_hash=protocol_hash, input_hash=input_hash)
            freeze_predictions_before_outcomes(predictions, output, ledger_path)
            print(json.dumps({"status": "pass", "predictions": len(predictions),
                              "source_groups": len({row.source_group for row in selected_records}),
                              "partition": "test" if args.adapter != 'deterministic_fake' else "synthetic_fixture",
                              "ledger": str(ledger_path)}, indent=2)); return 0
        if args.command == "freeze-candidates":
            protocol, protocol_hash = load_protocol(args.protocol)
            if args.seed != protocol["generation"]["seed"]:
                raise ContractError("candidate seed differs from frozen protocol")
            records = load_jsonl(args.input, require_outcome=False, pre_only=True)
            validate_grid(records, set(protocol["data"]["selection_repeats"] +
                                       protocol["data"]["evaluation_repeats"]),
                          protocol["data"]["candidate_count"])
            input_hash = file_sha256(args.input)
            out = []
            split_data = load_split(args.split, records, input_sha256=input_hash, protocol_sha256=protocol_hash)
            if split_data.get("status") != "ready":
                raise ContractError(f"split unavailable: {split_data.get('status')}")
            test_groups = {group for group, partition in split_data["assignments"].items() if partition == "test"}
            test_records = [row for row in records if row.source_group in test_groups]
            predictions = read_rows(args.predictions)
            freeze_prediction_rows(predictions, test_records, protocol_hash=protocol_hash, input_hash=input_hash)
            verify_prediction_before_outcome(predictions, Path(str(args.predictions) + ".ledger.jsonl"),
                                             test_records, require_real_time=False)
            calibration = json.loads(Path(args.offset_calibration).read_text(encoding="utf-8")) if args.offset_calibration else None
            if not all(row.raw.get('fixture_kind') for row in records):
                from .historical import require_real_calibration
                require_real_calibration(calibration)
            prediction_map = {tuple(row["candidate_key"]): row for row in predictions}
            parent_records = {}
            records_by_state = {}
            for record in records:
                if record.repeat_id == 0:
                    records_by_state.setdefault((record.source_group, record.state_id), []).append(record)
                if record.source_group in test_groups and record.candidate_slot == 0 and record.repeat_id == 0:
                    parent_records[(record.source_group, record.state_id)] = record
            expected_states = {(record.source_group, record.state_id) for record in records if record.source_group in test_groups}
            if set(parent_records) != expected_states:
                raise ContractError("generation parent slot 0 coverage mismatch")
            for record in parent_records.values():
                native_pool = sorted(records_by_state[(record.source_group, record.state_id)],
                                     key=lambda candidate: candidate.candidate_slot)
                native_pool = [candidate for candidate in native_pool if candidate.candidate_slot in (0, 1)]
                if len(native_pool) != 2:
                    raise ContractError("native reference requires exactly A/B slots 0 and 1")
                native_seed = int(sha256([record.source_group, record.state_id, args.seed, "native"])[:16], 16)
                native_record = native_pool[int(np.random.default_rng(native_seed).integers(len(native_pool)))]
                methods = ["event_repair", "blind_offset", "random_edit", "native", "unchanged"]
                for method in methods:
                    parent_record = native_record if method == "native" else record
                    item = prediction_map[parent_record.candidate_key]
                    candidate = generate_candidate(
                        record_to_preexecution(parent_record), Prediction(**item["prediction"]), method=method, seed=args.seed,
                        candidate_slot=parent_record.candidate_slot, protocol_sha256=protocol_hash,
                        input_file_sha256=input_hash, blind_offset_calibration=calibration)
                    row = candidate.as_dict()
                    row["provenance"] = {"prediction_id": item["prediction_id"],
                                          "prediction_record_sha256": item["record_sha256"],
                                          "prediction_created_ns": item["prediction_created_ns"]}
                    row["record_sha256"] = sha256(row)
                    out.append(row)
            freeze_candidates_before_outcomes(out, args.output, Path(str(args.output) + ".ledger.jsonl"))
            print(json.dumps({"status": "pass", "candidates": len(out)}, indent=2)); return 0
        if args.command == "analyze":
            protocol, protocol_hash = load_protocol(args.protocol)
            if _repeats(args.evaluation_repeats) != set(protocol["data"]["evaluation_repeats"]):
                raise ContractError("evaluation repeats differ from frozen protocol")
            selection_repeats = _repeats(args.selection_repeats) if args.selection_repeats else set()
            if selection_repeats != set(protocol["data"]["selection_repeats"]):
                raise ContractError("selection repeats differ from frozen protocol")
            records = load_jsonl(args.input, require_outcome=True)
            if not all(row.raw.get('fixture_kind') for row in records) and (not args.development_replay or args.generation_outcomes or args.candidates):
                raise ContractError('external JSONL is retrospective development only; real generated actions require server score from raw HDF5')
            validate_grid(records, selection_repeats | _repeats(args.evaluation_repeats), protocol['data']['candidate_count'])
            pre_records = load_jsonl(args.preexecution, require_outcome=False, pre_only=True)
            validate_grid(pre_records, set(protocol["data"]["selection_repeats"] +
                                           protocol["data"]["evaluation_repeats"]),
                          protocol["data"]["candidate_count"])
            input_hash = file_sha256(args.preexecution)
            outcome_hash = file_sha256(args.input)
            split_data = load_split(args.split, pre_records, input_sha256=input_hash,
                                    outcomes_sha256=outcome_hash, protocol_sha256=protocol_hash)
            if split_data.get("status") != "ready":
                raise ContractError(f"split unavailable: {split_data.get('status')}")
            if args.development_replay and split_data.get("independent_confirmation") is True:
                raise ContractError("development replay flag is forbidden for independent confirmation")
            require_real_time = not args.development_replay
            if {(r.unit_key) for r in records} != {(r.unit_key) for r in pre_records}:
                raise ContractError("outcome and pre-execution record grids differ")
            outcome_by_key = {row.unit_key: row for row in records}
            pre_by_key = {row.unit_key: row for row in pre_records}
            if len(outcome_by_key) != len(records) or len(pre_by_key) != len(pre_records):
                raise ContractError("duplicate record identity")
            for key in outcome_by_key:
                result_row, pre_row = outcome_by_key[key], pre_by_key[key]
                if result_row.unit_key != pre_row.unit_key or result_row.candidate_key != pre_row.candidate_key:
                    raise ContractError("outcome/pre-execution ordering or identity mismatch")
                if record_to_preexecution(result_row) != record_to_preexecution(pre_row) or result_row.initial_conditions != pre_row.initial_conditions:
                    raise ContractError("outcome/pre-execution input mismatch")
                if result_row.raw.get("fixture_kind") != pre_row.raw.get("fixture_kind"):
                    raise ContractError("outcome/pre-execution fixture classification mismatch")
            partitions = partition_records(records, split_data)
            test_sources = {row.source_group for row in partitions["test"]}
            test_pre_records = [row for row in pre_records if row.source_group in test_sources]
            eval_repeats = _repeats(args.evaluation_repeats)
            predictions = read_rows(args.predictions)
            freeze_prediction_rows(predictions, test_pre_records, protocol_hash=protocol_hash, input_hash=input_hash)
            if split_data.get("independent_confirmation") is True and any(
                    item["prediction"]["model_name"] == "deterministic_fake" for item in predictions):
                raise ContractError("fake model predictions cannot be used for independent confirmation")
            verify_prediction_before_outcome(predictions, Path(str(args.predictions) + ".ledger.jsonl"), records,
                                             require_real_time=require_real_time)
            test_predictions = [row for row in predictions if row["candidate_key"][0] in test_sources]
            analysis = evaluate_predictions(partitions["test"], test_predictions,
                                            evaluation_repeats=eval_repeats,
                                            selection_repeat_ids=selection_repeats)
            if args.generation_outcomes or args.candidates:
                if not args.generation_outcomes or not args.candidates:
                    raise ContractError("generation outcomes and frozen candidates must be supplied together")
                generation_rows = read_rows(args.generation_outcomes)
                candidate_rows = read_rows(args.candidates)
                bind_candidates(candidate_rows, pre_records, predictions, protocol_hash, input_hash)
                verify_candidate_before_outcome(candidate_rows, generation_rows,
                                                Path(str(args.candidates) + ".ledger.jsonl"),
                                                require_real_time=require_real_time)
                methods = load_generation_outcomes(
                    generation_rows, candidate_rows, repeat_ids=eval_repeats,
                    expected_source_states={(row.source_group, row.state_id) for row in partitions["test"]})
                analysis["active_generation"] = compare_generation_methods(methods)
            else:
                analysis["active_generation"] = {"status": "not_tested", "reason": "no generated outcome file"}
            independent = split_data.get("independent_confirmation") is True
            fixture = all(row.raw.get("fixture_kind") == "synthetic_dry_run" for row in records)
            analysis.update({"status": "synthetic_dry_run" if fixture else (
                                "independent_confirmation" if independent else "development_analysis"),
                             "split_manifest_sha256": split_data.get("manifest_sha256"),
                             "preexecution_input_sha256": input_hash,
                              "outcome_input_sha256": outcome_hash,
                             "predictions_file_sha256": file_sha256(args.predictions),
                             "protocol_sha256": protocol_hash,
                             "code_sha256": package_code_sha256(),
                             "test_source_groups": len(test_sources),
                             "history_reuse_warning": "historical Spatial data are development only"})
            _write_json(analysis, args.output); print(json.dumps({"status": analysis["status"]}, indent=2)); return 0
        if args.command == "report":
            write_report(json.loads(Path(args.analysis).read_text(encoding="utf-8")), args.output)
            print(args.output); return 0
        if args.command == "synthetic-demo":
            out = output_path_guard(args.output)
            out.mkdir(parents=True)
            raw = make_records(sources=30, states_per_source=2, candidates=3, repeats=4)
            write_records(raw, out / "data.jsonl")
            write_records(without_outcomes(raw), out / "preexecution.jsonl")
            print(json.dumps({"status": "created", "sources": 30, "data": str(out / "data.jsonl"),
                              "preexecution": str(out / "preexecution.jsonl"), "note": "synthetic only"}, indent=2)); return 0
        if args.command == "synthetic-run":
            out = output_path_guard(args.output)
            out.mkdir(parents=True)
            from .synthetic import exercise_cli
            exercise_cli(out, main)
            print(json.dumps({'status': 'synthetic_dry_run', 'output': str(out)})); return 0
    except (ContractError, OSError, KeyError, ValueError, TypeError) as error:
        error_path = write_error_record(getattr(args, "command", "unknown"), error,
                                        output=getattr(args, "output", None))
        print(json.dumps({"status": "error", "error": str(error)}, ensure_ascii=False), file=sys.stderr)
        if error_path:
            print(json.dumps({"error_record": str(error_path)}, ensure_ascii=False), file=sys.stderr)
        return 2
    return 2
