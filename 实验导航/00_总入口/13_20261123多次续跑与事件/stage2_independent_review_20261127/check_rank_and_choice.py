"""CPU-only independent rank, one-column choice, and source-held-out constant-slot checks."""

import gzip
import hashlib
import json
import sys
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
CHAIN = HERE.parent / 'headroom_event_chain_20261123'
EVENTS = ('E_contact', 'E_lift', 'E_hold', 'E_drop')
LABELS = ('success', *EVENTS)


def mean_rank(values):
    return np.array([np.count_nonzero(values < value) + (np.count_nonzero(values == value) + 1) / 2 for value in values])


def correlation(score, target, kind):
    if np.ptp(score) == 0 or np.ptp(target) == 0:
        return None
    if kind == 'spearman':
        return float(np.corrcoef(mean_rank(score), mean_rank(target))[0, 1])
    left, right = np.triu_indices(len(score), 1)
    score_sign = np.sign(score[left] - score[right])
    target_sign = np.sign(target[left] - target[right])
    denominator = np.sqrt(np.count_nonzero(score_sign) * np.count_nonzero(target_sign))
    return float(np.sum(score_sign * target_sign) / denominator)


def cluster_draw(states, groups):
    group_names = sorted({groups[state] for state in states})
    by_group = [np.array([state for state in states if groups[state] == group]) for group in group_names]
    rng = np.random.default_rng(195)
    for _ in range(2000):
        yield np.concatenate([by_group[index] for index in rng.choice(len(group_names), len(group_names), replace=True)])


def evaluate_rank_and_choice(grid, meta, indices, reported):
    success = grid[:, :, :, indices['success']]
    states = np.array([index for index, row in enumerate(meta) if row['layer'] == 'M'])
    groups = [row['source_group'] for row in meta]
    rank_output = {}
    for metric in ('spearman', 'kendall'):
        means = {}; result = {}; series = {}
        for label in LABELS:
            scores = grid[:, :, :, indices[label]] * (-1 if label == 'E_drop' else 1)
            valid_by_state = {}; with_constants = []
            for state in states:
                ranks = []
                for column in range(8):
                    rank = correlation(scores[state, :, column], success[state].sum(axis=1) - success[state, :, column], metric)
                    if rank is not None:
                        ranks.append(rank)
                if ranks:
                    valid_by_state[state] = np.mean(ranks)
                with_constants.append(sum(ranks) / 8)
            means[label] = valid_by_state
            corrected = float(np.mean(list(valid_by_state.values()))) if valid_by_state else None
            delivered = reported['rank'][label]['rho_rank' if metric == 'spearman' else 'tau_b']
            if metric == 'spearman' and not np.isclose(corrected, delivered, atol=1e-12):
                raise ValueError((label, corrected, delivered))
            result[label] = {'states': len(valid_by_state), 'reported': delivered, 'standard': corrected,
                             'including_constants_at_zero': float(np.mean(with_constants))}
            if metric == 'spearman':
                result[label]['reported_including_constants_at_zero'] = reported['rank_drop_bias'][label]['including_constants']
            if label != 'success':
                kept = [state for state in states if state in valid_by_state and state in means['success']]
                change = {state: valid_by_state[state] - means['success'][state] for state in kept}
                result[label]['paired_n'] = len(kept)
                result[label]['paired_delta'] = float(np.mean(list(change.values())))
                series[label] = np.asarray([np.mean([change[state] for state in draw]) for draw in cluster_draw(kept, groups)])
        pvalue = {label: np.mean(draw <= 0) or 1/2001 for label, draw in series.items()}
        for rank, label in enumerate(sorted(EVENTS, key=pvalue.get)):
            alpha = .05 / (len(EVENTS) - rank)
            result[label]['holm_ci'] = np.quantile(series[label], [alpha/2, 1-alpha/2]).tolist()
        rank_output[metric] = result
    selection = {}
    for label in LABELS:
        scores = grid[:, :, :, indices[label]] * (-1 if label == 'E_drop' else 1)
        by_state = []
        for state in states:
            values = []
            for column in range(8):
                target = (success[state].sum(axis=1) - success[state, :, column]) / 7
                chosen = scores[state, :, column] == scores[state, :, column].max()
                values.append(np.mean(target[chosen])-np.mean(target))
            by_state.append(np.mean(values))
        selection[label] = np.array(by_state)
    state_draws = list(cluster_draw(states, groups))
    state_pos = {state: pos for pos, state in enumerate(states)}
    local_draws = [np.array([state_pos[state] for state in draw]) for draw in state_draws]
    def estimate(values):
        return {'point': float(np.mean(values)), 'interval95': np.quantile([np.mean(values[draw]) for draw in local_draws], [.025, .975]).tolist()}
    choices = {}
    for label, values in selection.items():
        choices[label] = {'gain_over_random': estimate(values), 'difference_vs_success': estimate(values - selection['success'])}
        if label in EVENTS:
            if not np.isclose(choices[label]['difference_vs_success']['point'], reported['delta_selection'][label]['delta_sel'], atol=1e-12):
                raise ValueError(label)
            if not np.allclose(choices[label]['difference_vs_success']['interval95'], [reported['selection_intervals'][label][key] for key in ('lo','hi')], atol=1e-12):
                raise ValueError(label+' interval')
    success_by_slot = success[states].mean(axis=2)
    source_summaries = {}; held_out = []
    for state in states:
        other = [number for number in states if groups[number] != groups[state]]
        estimate_outside_group = np.sum(success[other], axis=(0,2))
        winning = np.flatnonzero(estimate_outside_group == max(estimate_outside_group))
        source_summaries[groups[state]] = winning.tolist()
        held_out.append(np.mean(success[state, winning]) - np.mean(success[state]))
    return {'states':len(states),'sources':len(set(groups[state] for state in states)),
            'rank':rank_output, 'selection':choices, 'available_space_a1':reported['delta_selection']['E_contact']['available_space'],
            'constant_slot': {'order':['native_0','+x','-x','+y','-y','+z','-z'],
                              'random_rate':float(success_by_slot.mean()),'slot_rates':success_by_slot.mean(axis=0).tolist(),
                              'states_with_at_least_one_perfect_8_of_8':int(np.any(success_by_slot == 1,axis=1).sum()),
                              'best_global_slot_learned_outside_each_source':source_summaries,
                              'leave_one_source_out_gain_vs_uniform':float(np.mean(held_out)),
                              'warning':'Exploratory one-decision measurement on known M, not fresh confirmation or closed-loop performance.'}}


def overall_subsets(grid, meta, indices, reported):
    layer_sizes = {'M':30, 'F':31, 'S':501}
    weights = np.asarray([layer_sizes[row['layer']] / (562 * sum(other['layer']==row['layer'] for other in meta)) for row in meta])
    def pooled_rho(data, kept):
        values = data[kept]; candidates, repeats = values.shape[1:]; included_weights=weights[kept]
        rows = values.mean(axis=2, keepdims=True); columns = values.mean(axis=1,keepdims=True); mean = values.mean(axis=(1,2),keepdims=True)
        ms_candidate = repeats * np.sum((rows-mean)**2,axis=(1,2)) / (candidates-1)
        ms_residual = np.sum((values-rows-columns+mean)**2,axis=(1,2)) / ((candidates-1)*(repeats-1))
        candidate = max(0, np.dot(included_weights,ms_candidate-ms_residual)/repeats); residual=np.dot(included_weights,ms_residual)
        return float(residual/(residual+candidate))
    result={}
    for label, flag in [('E_contact','start_contact'),('E_lift','start_lifted')]:
        flags=grid[:,:,:,indices[flag]]
        if not np.all(flags==flags[:,:1,:1]):
            raise ValueError(flag)
        kept=flags[:,0,0]==0
        data=grid[:,:,:,indices[label]]
        all_rho=pooled_rho(data,np.ones(len(meta),dtype=bool))
        if not np.isclose(all_rho,reported['rho'][label]['rho']):
            raise ValueError(label)
        result[label]={'reported_all_states':len(meta),'reported_rho':all_rho,'retained':int(kept.sum()),
                       'excluded_by_layer':{layer:int(sum(not kept[pos] and row['layer']==layer for pos,row in enumerate(meta))) for layer in layer_sizes},
                       'rho_with_start_exclusion_same_frame_weights':pooled_rho(data,kept),
                       'paired_success_rho_with_same_filter':pooled_rho(grid[:,:,:,indices['success']],kept)}
    return result


def known_answers():
    import importlib.util
    sys.path.insert(0, str(CHAIN / 'stage0/events'))
    import events
    path = CHAIN / 'stage2/analysis_sources/analysis.py'
    spec = importlib.util.spec_from_file_location('recorded_analysis', path)
    recorded = importlib.util.module_from_spec(spec); spec.loader.exec_module(recorded)
    identical = np.array([0,0,1])
    first = np.zeros((18,2), dtype=bool); first[1:4]=True; first[8:14]=True
    def measured(contact, heights):
        return events.compute(events.Trace(contact, np.array(heights), np.ones(len(heights)-1),
                              {'steps':len(heights)-1,'decision_step':0,'termination':'horizon'}), 0.)
    onset = measured(first, np.zeros(len(first)))
    rising = measured(np.zeros((8,2), dtype=bool), [.03,.031,.036,.041,.046,.051,.056,.061])
    return {'identical_scores':[0,0,1],'tau_b_recorded':recorded.kendall_tau_b(identical,identical),
            'tau_b_standard':correlation(identical,identical,'kendall'), 'first_qualifying_contact_starts_at':1,
            'reported_onset':onset['E_contact_onset'],'monotone_rising_gap_reported_drop':int(rising['E_drop'])}


def main():
    payload = gzip.decompress((HERE/'statistics/raw_metrics.json.gz').read_bytes())
    raw = json.loads(payload)
    indices = {label:pos for pos,label in enumerate(raw['labels'])}
    meta = raw['meta']; native = np.array(raw['native'], dtype=np.int64)
    grid=np.concatenate((native[:,:1],np.array(raw['offset'],dtype=np.int64)),axis=1)
    recorded=json.loads((CHAIN/'stage2/results.json').read_bytes())
    assert grid.shape[:3] == (70,7,8)
    out={'raw_uncompressed_sha256':hashlib.sha256(payload).hexdigest(), 'known_answers':known_answers(),
         'M':evaluate_rank_and_choice(grid,meta,indices,recorded['M']),
         'overall':overall_subsets(grid,meta,indices,recorded['overall'])}
    (HERE/'rank_and_choice.json').write_text(json.dumps(out, ensure_ascii=False, indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print(json.dumps({'known_answers':out['known_answers'],'cut':out['overall'],'one_column_contact':out['M']['selection']['E_contact'],
                      'constant_slot':out['M']['constant_slot']['leave_one_source_out_gain_vs_uniform']},ensure_ascii=True))


if __name__=='__main__':
    main()
