"""CPU-only pricing audit. The SSH worker only reads the frozen, non-test grid."""

import argparse
import hashlib
import itertools
import json
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np


CHAIN = 'headroom_event_chain_20261123'
SERVER = 'server.example.invalid'
REMOTE_ROOT = Path('/srv/wam/data/WAMFailureRoutes') / CHAIN
REMOTE_PYTHON = '/srv/wam/user/LIBERO-plus/.venv/bin/python'
FROZEN = {
    'stage1/protocol.json': 'b156778dbff8cc7cc7747ddf4cda26eeda546774d620661ae7027026ab038ce6',
    'stage1/protocol_final.json': '95077bee4c80b692de08a08a44d4a612407ff0659976410acaf7c8d80248ebbb',
    'stage0/events/events.py': '51249e798034a6b0948b61b856bc6eeddebdda193687965df5ea8fcce4291f01',
    'stage0/events/initial_heights.json': 'e9c0982592d69ba6bf3edb2611ebfa1b0629d0492b5f7ddd97c563f9b457ea82',
    'stage1/results.json': '18194edd6ef5febfc090d5cc8d1c5c552cacbb08177703f43025b858ab67c7c2',
}
ALLOWED = {'fit', 'validation', 'calibration', 'development'}
EVENTS = ('E_contact', 'E_lift', 'E_hold', 'E_drop')
PREFIX = tuple('prefix_' + event for event in EVENTS)
LABELS = ('success',) + EVENTS + PREFIX
DIRECTIONS = np.array([-1 if label.endswith('E_drop') else 1 for label in LABELS])
BUDGETS = (1, 2, 4, 7)
N_BOOT = 2000
SEED = 195


def require(condition, message):
    if not condition:
        raise ValueError(message)


def file_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def digest(value):
    return hashlib.sha256(value).hexdigest()


def verify_files(root):
    for name, expected in FROZEN.items():
        require(digest((root / name).read_bytes()) == expected, f'frozen input mismatch: {name}')


def read_grid():
    import h5py

    root = REMOTE_ROOT
    verify_files(root)
    protocol = file_json(root / 'stage1/protocol.json')
    config = file_json(root / 'stage1/protocol_final.json')['configuration']
    repeats = config['repetitions']
    require(repeats == list(range(1, 9)), 'expected r=1..8 only')
    plan = []
    for layer, expected in [('M', 30), ('F', 8), ('S', 32)]:
        require(config['n_' + layer] == expected, 'frozen sampling size changed')
        rows = protocol['details'][layer][:expected]
        require([row['state_id'] for row in rows] == protocol['order'][layer][:expected], 'state order')
        for row in rows:
            require(row['partition'] in ALLOWED, 'refusing out-of-scope partition')
            plan.append({'layer': layer, **row})
    run_root = (root / 'stage1/runs').resolve(strict=True)
    require(run_root == root / 'stage1/runs', 'unexpected run root')
    allowed_ids = {row['state_id'] for row in plan}
    require(len(allowed_ids) == 70 and {path.name for path in run_root.iterdir()} == allowed_ids,
            'unexpected state directory, or missing frozen states')
    heights = file_json(root / 'stage0/events/initial_heights.json')['heights']
    sys.path.insert(0, str(root / 'stage0/events'))
    import events

    matrix = np.full((len(plan), 4, len(repeats), len(LABELS)), -1, dtype=int)
    for index, row in enumerate(plan):
        state = row['state_id']
        state_dir = run_root / state
        require(state_dir.resolve(strict=True) == state_dir, 'unexpected state symlink')
        require({path.name for path in state_dir.iterdir()} == {f'r{rep}' for rep in repeats},
                f'{state}: unexpected or missing repetition')
        candidates = {}
        for rep in repeats:
            column = state_dir / f'r{rep}'
            require(column.resolve(strict=True) == column, 'unexpected column symlink')
            all_paths = sorted(column.iterdir())
            paths = [path for path in all_paths if path.suffix == '.hdf5']
            require(len(paths) == 4 and all(path.with_suffix('.json').is_file() for path in paths),
                    f'{column}: expected four HDF5 runs and four sidecars')
            schedules = set()
            for path in paths:
                require(path.resolve(strict=True) == path and path.is_file() and
                        re.fullmatch(r'candidate_[0-9a-f]{32}_rep' + str(rep) + r'\.hdf5', path.name),
                        f'unexpected run file: {path}')
                with h5py.File(path, 'r') as handle:
                    meta = json.loads(handle.attrs['metadata'])
                    for key in ('state_id', 'partition', 'source_group', 'decision_step', 'task'):
                        require(meta[key] == row[key], f'{path}: mismatched {key}')
                    slot = meta['candidate_slot']
                    require(0 <= slot < 4 and meta['repetition'] == rep and
                            matrix[index, slot, rep - 1, 0] == -1, 'wrong/duplicate cell')
                    candidate = meta['candidate_id']
                    require(path.name == f"{meta['repeat_id']}.hdf5" and
                            candidates.setdefault(slot, candidate) == candidate, 'candidate identity drift')
                    schedules.add(tuple((entry['absolute_step'], entry['seed']) for entry in meta['continuation']))
                    success = int(handle['truth/success'][:].any())
                    require(success == int(meta['terminal_success']), 'success_any inconsistent with metadata')
                trace = events.load_trace(path)
                require(len(trace.command) >= 16, 'prefix shorter than action block')
                prefix = events.Trace(trace.contacts[:17], trace.pose_z[:17], trace.command[:16],
                                      {**trace.extra, 'steps': 16})
                whole = events.compute(trace, heights[row['source_group']])
                block = events.compute(prefix, heights[row['source_group']])
                matrix[index, slot, rep - 1] = [success, *[whole[name] for name in EVENTS],
                                                *[block[name] for name in EVENTS]]
            require(len(schedules) == 1, f'{column}: four slots do not share continuation seeds')
        require(len(set(candidates.values())) == 4, f'{state}: duplicate candidate identity')
    require(np.min(matrix) >= 0, 'missing cell')
    return {'meta': plan, 'values': matrix.tolist(), 'labels': LABELS}


def prices(values, budget):
    """For each state and selector, average the held-out gains over all seed-column splits."""
    columns = values.shape[2]
    oriented = values * DIRECTIONS
    gains, oracle = [], []
    for selection in itertools.combinations(range(columns), budget):
        rest = [column for column in range(columns) if column not in selection]
        scores = np.take(oriented, selection, axis=2).sum(axis=2)
        evaluation = np.take(values[:, :, :, 0], rest, axis=2).mean(axis=2)
        centered = evaluation - evaluation.mean(axis=1, keepdims=True)
        tied = scores == scores.max(axis=1, keepdims=True)
        gains.append((tied * centered[:, :, None]).sum(axis=1) / tied.sum(axis=1))
        oracle.append(centered.max(axis=1))
    return np.mean(gains, axis=0), np.mean(oracle, axis=0)


def self_test():
    values = np.zeros((1, 4, 8, len(LABELS)), dtype=int)
    for budget in BUDGETS:
        require(not np.any(prices(values, budget)[0]), 'tied scores must give zero gain')
    values[:, 0, :, 0] = 1
    values[:, 0, :, LABELS.index('E_hold')] = 9
    values[:, 1:, :, LABELS.index('E_drop')] = 1
    for budget in BUDGETS:
        gains, oracle = prices(values, budget)
        np.testing.assert_allclose(gains[0, [0, LABELS.index('E_hold'), LABELS.index('E_drop')]], .75)
        np.testing.assert_allclose(oracle, .75)
    values[:] = 0
    for column in range(8):
        values[0, column % 4, column, 0] = 1
    np.testing.assert_allclose(prices(values, 1)[0][0, 0], 1 / 7 - 1 / 4)


def cluster_weights(meta):
    groups = np.array([row['source_group'] for row in meta])
    keys = sorted(set(groups))
    draws = np.random.default_rng(SEED).choice(len(keys), (N_BOOT, len(keys)), replace=True)
    counts = np.stack([(draws == index).sum(axis=1) for index in range(len(keys))], axis=1)
    weights = counts[:, np.searchsorted(keys, groups)]
    return weights / weights.sum(axis=1, keepdims=True)


def summarize(series, weights):
    bounds = np.percentile(weights @ series, [2.5, 97.5])
    return {'point': float(np.mean(series)), 'lo95': float(bounds[0]), 'hi95': float(bounds[1])}


def analyze(grid, frozen_results):
    meta = grid['meta']
    values = np.asarray(grid['values'], dtype=int)
    require(grid['labels'] == list(LABELS) and values.shape == (70, 4, 8, len(LABELS)), 'input shape')
    answer = {
        'type': 'exploratory_existing_trajectory_pricing_not_a_frozen_gate_or_model_result',
        'data_root': str(REMOTE_ROOT.as_posix()), 'frozen_file_sha256': FROZEN,
        'derived_grid_sha256': digest(json.dumps(grid, sort_keys=True, separators=(',', ':')).encode()),
        'units': 'differences in success probability (multiply by 100 for percentage points)',
        'design': {'states_used': 70, 'states_expected': 70, 'cells_used': 2240, 'cells_expected': 2240,
                   'allowed_partitions': sorted(ALLOWED), 'r': list(range(1, 9)), 'slots': 4,
                   'seed_cluster': 'four slots share the complete schedule within each state/column',
                   'bootstrap': {'unit': 'source_group within stratum; paired across selectors',
                                 'draws': N_BOOT, 'seed': SEED, 'interval': 'pointwise percentile'},
                   'selection_budgets': list(BUDGETS), 'tie_rule': 'uniform among all maxima',
                   'event_scores': 'mean per selection column; negate E_drop; raw frame count for E_hold',
                   'prefix': 'same frozen thresholds on first 16 actions (frames 0..16), not whole-run onset'},
        'strata': {}, 'M_partition_sensitivity_a4': {}, 'overall_point': {}, 'checks': {},
    }
    per_budget = {budget: prices(values, budget) for budget in BUDGETS}
    for name in ('M', 'F', 'S'):
        index = [idx for idx, row in enumerate(meta) if row['layer'] == name]
        group_meta = [meta[idx] for idx in index]
        subset = values[index]
        groups = {row['source_group'] for row in group_meta}
        weights = cluster_weights(group_meta)
        success = subset[:, :, :, 0]
        state_gain_table = {}
        for budget, (full_gains, full_oracle) in per_budget.items():
            gains, oracle = full_gains[index], full_oracle[index]
            summary = {'success_gain': summarize(gains[:, 0], weights),
                       'evaluation_set_oracle_gain': summarize(oracle, weights), 'selectors': {}}
            for number, label in enumerate(LABELS[1:], start=1):
                summary['selectors'][label] = {'gain': summarize(gains[:, number], weights),
                                              'vs_success': summarize(gains[:, number] - gains[:, 0], weights)}
            state_gain_table[str(budget)] = summary
            if name == 'M' and budget == 4:
                for partition in ('development', 'nondevelopment'):
                    mask = [idx for idx, row in enumerate(group_meta)
                            if (row['partition'] == 'development') == (partition == 'development')]
                    answer['M_partition_sensitivity_a4'][partition] = {
                        'states': len(mask), 'sources': len({group_meta[idx]['source_group'] for idx in mask}),
                        'point_gain': dict(zip(LABELS, np.mean(gains[mask], axis=0).tolist())),
                    }
        answer['strata'][name] = {
            'states_used': len(index), 'states_expected': {'M': 30, 'F': 8, 'S': 32}[name],
            'sources': len(groups), 'partition_counts': dict(Counter(row['partition'] for row in group_meta)),
            'states_with_any_mixed_fresh_column': int(np.any(np.ptp(success, axis=1) > 0, axis=1).sum()),
            'prefix_varying_across_columns_candidate_cells': dict(zip(PREFIX,
                np.sum(np.ptp(subset[:, :, :, -4:], axis=2) > 0, axis=(0, 1)).tolist())),
            'prefix_varying_across_candidates_states': dict(zip(PREFIX,
                np.any(np.ptp(subset[:, :, :, -4:], axis=1) > 0, axis=1).sum(axis=0).tolist())),
            'budgets': state_gain_table,
        }
        for label in EVENTS:
            frozen = frozen_results[name]['delta_selection'][label]
            calculated = state_gain_table['1']['selectors'][label]
            np.testing.assert_allclose([calculated['gain']['point'], calculated['vs_success']['point']],
                                       [frozen['gain_event'], frozen['delta_sel']], rtol=0, atol=1e-12)
            if name == 'M':
                for side in ('lo', 'hi'):
                    expected = frozen_results[name]['selection_intervals'][label][side]
                    np.testing.assert_allclose(calculated['vs_success'][side + '95'], expected, rtol=0, atol=1e-12)
        for budget in BUDGETS:
            key = f'budget_a{budget}'
            if key in frozen_results[name]:
                np.testing.assert_allclose(state_gain_table[str(budget)]['success_gain']['point'],
                                           frozen_results[name][key]['gain'], rtol=0, atol=1e-12)
    for budget in BUDGETS:
        point = np.zeros(len(LABELS))
        for layer, size in [('M', 30), ('F', 31), ('S', 501)]:
            group = answer['strata'][layer]['budgets'][str(budget)]
            point += size / 562 * np.array([group['success_gain']['point'],
                            *[group['selectors'][label]['gain']['point'] for label in LABELS[1:]]])
        answer['overall_point'][str(budget)] = dict(zip(LABELS, point.tolist()))
    answer['checks'] = {'known_answer_tests': 'passed', 'published_a1_event_gain_delta_ci_all_layers': 'matched',
                        'available_published_success_budget_points': 'matched', 'absolute_tolerance': 1e-12}
    return answer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--self-test', action='store_true')
    mode.add_argument('--read-grid', action='store_true', help='stdout-only worker on the data host')
    args = parser.parse_args()
    self_test()
    if args.self_test:
        print('known-answer tests passed')
    elif args.read_grid:
        print(json.dumps(read_grid(), separators=(',', ':')))
    else:
        script = Path(__file__).resolve()
        repository = script.parents[1]
        root = repository / 'outputs' / CHAIN
        verify_files(root)
        command = ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10', '-o', 'StrictHostKeyChecking=yes',
                   '-o', 'UpdateHostKeys=no', SERVER, 'env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 '
                   + REMOTE_PYTHON + ' -B - --read-grid']
        response = subprocess.run(command, input=script.read_bytes(), stdout=subprocess.PIPE, check=True, timeout=900)
        result = analyze(json.loads(response.stdout), file_json(root / 'stage1/results.json'))
        path = repository / 'outputs/direction_review_20261126/event_pricing.json'
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
        print(path)


if __name__ == '__main__':
    main()
