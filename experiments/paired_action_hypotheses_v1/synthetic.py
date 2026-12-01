"""Small synthetic end-to-end case used only for CPU known-answer checks."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .core import output_path_guard, sha256


def synthetic_offset_calibration() -> dict:
    calibration = {"calibration_id": "synthetic-calibration-v1", "source": "synthetic unit-test fixture",
                   "target_cm": 5.0,
                   "measured_m_per_unit_step": {"x": .01027, "y": .01217, "z": .01149},
                   "channels": {"x": 0, "y": 1, "z": 2}}
    return calibration | {"sha256": sha256(calibration)}


def make_records(*, sources: int = 12, states_per_source: int = 2, candidates: int = 3,
                 repeats: int = 4) -> list[dict]:
    rows = []
    for source in range(sources):
        for state in range(states_per_source):
            for candidate in range(candidates):
                action = np.zeros((16, 7), dtype=float)
                action[:, 2] = (candidate - 1) * .1
                action[:, 6] = .4 + candidate * .1
                for repeat in range(repeats):
                    success = bool((candidate + repeat + state) % candidates != 0)
                    events = {"E_contact": int(success or candidate == 2), "E_lift": int(candidate > 0),
                              "E_hold": float(2 + candidate + repeat), "E_drop": int(not success and repeat % 2 == 0)}
                    rows.append({"fixture_kind": "synthetic_dry_run", "source_group": f"source-{source}",
                                 "state_id": f"state-{source}-{state}", "task": "synthetic",
                                 "candidate_id": f"candidate-{source}-{state}-{candidate}",
                                 "candidate_slot": candidate, "repeat_id": repeat, "action": action.tolist(),
                                 "initial_conditions": {"start_contact": 0, "start_lifted": 0,
                                                        "remaining_horizon": 220},
                                 "model_input": {"observation": {"proprio": [float(state)]}, "language": "synthetic"},
                                 "outcome": {"success": success, "events": events,
                                             "observed_at_ns": 1_700_000_000_000_000_000 + repeat}})
    return rows


def write_records(rows: list[dict], path: str | Path) -> Path:
    target = output_path_guard(path)
    target.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows), encoding="utf-8")
    return target


def without_outcomes(rows: list[dict]) -> list[dict]:
    return [{key: value for key, value in row.items() if key != "outcome"} for row in rows]


def exercise_cli(out, invoke):
    from .core import ContractError, read_rows
    from .historical import save
    protocol = Path(__file__).with_name('protocol.json')
    raw = make_records(sources=10,states_per_source=1)
    pre = write_records(without_outcomes(raw),out/'preexecution.jsonl')
    def run(*args):
        if invoke(list(map(str,args))) != 0:
            raise ContractError(f'synthetic CLI step failed: {args[0]}')
    run('check-input','--input',pre,'--pre-only','--protocol',protocol,'--output',out/'check.json')
    run('make-split','--input',pre,'--protocol',protocol,'--output',out/'split.json')
    run('verify-split','--input',pre,'--protocol',protocol,'--split',out/'split.json')
    pred=out/'predictions.jsonl'; candidates=out/'candidates.jsonl'
    run('predict','--input',pre,'--protocol',protocol,'--output',pred,'--adapter','deterministic_fake',
        '--synthetic-fixture','--split',out/'split.json','--partition','test')
    scale=save(out/'calibration.json',synthetic_offset_calibration())
    run('freeze-candidates','--input',pre,'--protocol',protocol,'--predictions',pred,'--split',out/'split.json',
        '--output',candidates,'--method','all','--offset-calibration',scale)
    units=[dict(generated_candidate_id=item['candidate_id'],source_group=item['source_group'],state_id=item['state_id'],repeat_id=rep,
                success=bool(np.asarray(item['action'])[:,2].mean() + .02*rep > -.06),observed_at_ns=1_700_000_000_000_000_000+rep)
           for item in read_rows(candidates) for rep in (2,3)]
    run('analyze','--input',write_records(raw,out/'outcomes.jsonl'),'--preexecution',pre,'--predictions',pred,'--protocol',protocol,
        '--split',out/'split.json','--output',out/'analysis.json','--candidates',candidates,'--generation-outcomes',
        write_records(units,out/'generated_fixture.jsonl'),'--development-replay')
    run('report','--analysis',out/'analysis.json','--output',out/'report.md')

