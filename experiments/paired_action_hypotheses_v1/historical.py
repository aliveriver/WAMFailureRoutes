"""Read the declared development subset; never search for new sources or test labels."""
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np

from .core import ContractError, EVENTS, file_sha256, output_path_guard, sha256, validate_action

CHAIN = Path('/home/Data3/duankaidi/WAMFailureRoutes/headroom_event_chain_20261123')
PLAN_HASH = 'cdeec089288c5c151379b51e2043d50a34bff3b98add4550e5765c9ae0a28e02'
SCALE_HASH = 'dfa06c112b46a305df7b2bdeae8b2bcb740ba931c2214de51f9171b1224adadd'
SLOPES = dict(x=.010269712016075292, y=.012173519433719446, z=.011494086087548205)
PARTITIONS = {'fit', 'calibration', 'validation', 'development'}


def need(condition, message):
    if not condition:
        raise ContractError(str(message))


def checked_json(path, digest):
    raw = Path(path).read_bytes()
    need(hashlib.sha256(raw).hexdigest() == digest, f'changed dependency: {path}')
    return json.loads(raw)


def save(path, value):
    target = output_path_guard(path)
    with target.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(value, stream, sort_keys=True, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write('\n')
    return target


def calibrated(slopes=SLOPES):
    data = dict(calibration_id='stage2-measured-per-axis', source=SCALE_HASH, target_cm=5.0,
                measured_m_per_unit_step=slopes, channels=dict(x=0, y=1, z=2))
    return data | {'sha256': sha256(data)}


def require_real_calibration(value):
    need(value == calibrated(), 'blind offset must use the pinned historical physical calibration, not a fixture')


def chosen_axis(state_id):
    return 1 + int(sha256([195, state_id, 'pool-offset'])[:16], 16) % 6


def segments(mask):
    edges = np.diff(np.r_[False, mask, False].astype('int8'))
    return list(zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)))


def measured(contacts, heights, actions, successes, rest, horizon):
    contacts, heights, actions, successes = map(np.asarray, (contacts, heights, actions, successes))
    need(contacts.shape == (horizon+1, 2) and heights.shape == (horizon+1,) and actions.shape == (horizon, 7)
         and successes.shape == (horizon,) and contacts.dtype.kind == successes.dtype.kind == 'b'
         and np.isfinite(heights).all() and np.isfinite(actions).all() and np.isfinite(rest)
         and abs(actions).max() <= 1, 'invalid raw trajectory')
    bilateral = contacts.all(axis=1); lifted = heights >= rest + .03
    hold = max((end - start for start, end in segments(bilateral)), default=0)
    drop = any(end-start >= 5 and np.ptp(heights[start:end]) >= .02
               for start, end in segments(lifted & ~bilateral & np.r_[False, actions[:, 6] > .5]))
    return {'success': bool(successes.any()), 'events': dict(zip(EVENTS, map(int, (
        hold >= 3, any(end-start >= 3 for start, end in segments(lifted)), hold, drop))))}


def observed(handle, rest, horizon, action):
    controls = handle['actions/full_executed'][:]
    need(np.array_equal(controls[:16], action), 'actual trajectory differs from frozen first block')
    return measured(handle['truth/finger_contacts'][:], handle['truth/object_pose'][:, 2], controls,
                    handle['truth/success'][:], rest, horizon)


def index(chain=CHAIN):
    plan = checked_json(chain/'stage2/protocol.json', PLAN_HASH); bounds = plan['bound_files']
    native = checked_json(chain/'stage1/protocol.json', bounds['stage1/protocol.json'])
    levels = {'M': plan['m_states'], **plan['optional_fs_states']}
    rows = []
    for layer, size in [('M', 30), ('F', 8), ('S', 32)]:
        batch = native['details'][layer][:size]
        need(len(batch) == size and levels[layer] == [row['state_id'] for row in batch], 'state whitelist mismatch')
        for row in batch:
            need(row['partition'] in PARTITIONS, 'original test or unknown source partition cannot be opened')
        rows.extend(batch)
    need(len({row['state_id'] for row in rows}) == 70, 'state whitelist not unique')
    return plan, rows


def artifact(path, chain):
    path = Path(path).resolve(strict=True); chain = Path(chain).resolve(strict=True)
    need(path.is_relative_to(chain), 'untrusted historical run path')
    side = json.loads(path.with_suffix('.json').read_bytes())
    need(path.stat().st_size == side['bytes'] and file_sha256(path) == side['data_sha256'], f'raw hash mismatch: {path}')
    return side


def inspect_start(path, identity, rest, chain, verify=True):
    side = artifact(path, chain) if verify else None
    with h5py.File(path, 'r') as handle:
        meta = json.loads(handle.attrs['metadata'])
        for name in ('state_id', 'source_group', 'partition', 'task', 'decision_step'):
            need(meta[name] == identity[name] and meta['partition'] in PARTITIONS, 'wrong start identity')
        need(meta['repetition'] == 1 and (not side or side['candidate_id'] == meta['candidate_id']), 'wrong reference repetition')
        action = validate_action(handle['actions/executed_actions'][:]); obs = handle['model_input']
        need(np.array_equal(obs['actions'][:], action.astype('float32')), 'model and executed blocks differ')
        images = {name: obs[name][:] for name in ('primary_image', 'wrist_image', 'proprio')}
        need(images['proprio'].shape == (9,) and all(images[name].shape == (224,224,3) and images[name].dtype == 'uint8'
             for name in ('primary_image', 'wrist_image')), 'invalid initial cameras/proprio')
        flags = dict(start_contact=int(handle['truth/finger_contacts'][0].all()),
                     start_lifted=int(handle['truth/object_pose'][0, 2] >= rest + .03), remaining_horizon=220-meta['decision_step'])
    return meta, action, images, flags


def prepare(out, chain=CHAIN):
    from .synthetic import write_records
    from .cli import main
    plan, states = index(chain); bounds = plan['bound_files']
    heights = checked_json(chain/'stage0/events/initial_heights.json', bounds['stage0/events/initial_heights.json'])['heights']
    scale = checked_json(chain/'stage2/action_to_metres.json', SCALE_HASH)['empirical_per_step']
    calibration = calibrated({axis: scale[axis]['metres_per_action_unit'] for axis in SLOPES}); require_real_calibration(calibration)
    raw_index = checked_json(chain/'stage0/candidates.json', bounds['stage0/candidates.json'])
    original = {(row['state_id'], row['slot']): row for row in raw_index}
    offsets = checked_json(chain/'stage2/offset_manifest.json', bounds['stage2/offset_manifest.json'])
    paths = {(row['state_id'], row['offset_slot']): row for row in offsets['entries']+offsets['extension_entries'] if row['repetition'] == 1}
    output_path_guard(out).mkdir(); (out/'inputs').mkdir(); pre, refs = [], {}
    for state in states:
        sid, group = state['state_id'], state['source_group']; rest = heights[group]; axis = chosen_axis(sid)
        first = paths[sid, 0]; reference = chain/first['native_slot0_reference']
        native_paths = list(reference.parent.glob('*.hdf5')); need(len(native_paths)==4, 'native pool incomplete')
        slot_one, = [path for path in native_paths if json.loads(path.with_suffix('.json').read_bytes())['candidate_slot']==1]
        group_refs = []; first_obs = None
        for slot, path in enumerate([reference, slot_one, chain/paths[sid, axis]['expected_path']]):
            meta, action, obs, flags = inspect_start(path, state, rest, chain)
            parent = original[sid, 1 if slot == 1 else 0]
            need(parent['partition'] == state['partition'] and meta['candidate_id'] == parent['candidate_id'] and
                 (meta.get('offset_slot') == axis if slot == 2 else meta['candidate_slot'] == slot and 'offset_slot' not in meta), 'wrong candidate')
            if first_obs is None:
                first_obs, first_flags = obs, flags
            else:
                need(flags == first_flags and all(np.array_equal(first_obs[name], obs[name]) for name in obs), 'candidates see different initial states')
            cid = parent['candidate_id'] if slot < 2 else f"{parent['candidate_id']}_off{axis}"
            input_path = out/'inputs'/f'{sid}_{slot}.h5'
            with h5py.File(input_path, 'x') as handle:
                for name, value in obs.items(): handle.create_dataset(name, data=value)
                handle.create_dataset('actions', data=action)
            pre.extend(dict(source_group=group, state_id=sid, task=state['task'], candidate_id=cid,
                       candidate_slot=slot, repeat_id=rep, initial_conditions=flags, action=action.tolist(),
                model_input={'observation': {'proprio': obs['proprio'].tolist(), 'sensor_file_sha256': file_sha256(input_path),
                                             'task_sha256': hashlib.sha256(state['task'].replace('_',' ').encode()).hexdigest()},
                                    'language': state['task'].replace('_',' ')}) for rep in range(4))
            group_refs.append(dict(candidate_id=cid, raw_parent=parent['candidate_id'], offset_slot=axis if slot==2 else None,
                                   reference=str(path.relative_to(chain)), input_sha256=file_sha256(input_path)))
        refs[sid] = dict(source_group=group, task=state['task'], partition=state['partition'], decision_step=state['decision_step'],
                         rest_z=rest, original=original[sid, 0]['raw'], candidates=group_refs)
    prefile = write_records(pre, out/'preexecution.jsonl'); protocol = Path(__file__).with_name('protocol.json')
    need(main(['make-split','--input',str(prefile),'--protocol',str(protocol),'--output',str(out/'split.json')]) == 0, 'split failed')
    save(out/'calibration.json', calibration)
    save(out/'references.json', {'historical_plan': PLAN_HASH, 'preexecution_sha256': file_sha256(prefile),'states':refs})
    split = json.loads((out/'split.json').read_bytes()); training = {key for key, value in split['assignments'].items() if value=='train'}
    write_records(replay_outcomes(out, pre, training, refs, chain), out/'training.jsonl')


def replay_outcomes(out, rows, groups, refs, chain=CHAIN):
    result = []
    for row in rows:
        if row['source_group'] not in groups: continue
        state = refs[row['state_id']]; slot = row['candidate_slot']; rep = row['repeat_id']+1
        ref = state['candidates'][slot]; start = chain/ref['reference']
        need(start.name.endswith('_rep1.hdf5'), 'unexpected historical filename')
        path = start.parent.parent/f'r{rep}'/(start.name[:-len('_rep1.hdf5')]+f'_rep{rep}.hdf5'); artifact(path, chain)
        with h5py.File(path, 'r') as handle:
            meta = json.loads(handle.attrs['metadata']); need(meta['candidate_id']==ref['raw_parent'] and
                meta['repetition']==rep and meta.get('offset_slot')==ref['offset_slot'] and meta['candidate_slot']==(0 if slot==2 else slot)
                and all(meta[name]==state[name] for name in ('source_group','task','partition','decision_step')) and meta['state_id']==row['state_id'], 'historical repetition identity mismatch')
            label = observed(handle, state['rest_z'], row['initial_conditions']['remaining_horizon'], row['action'])
            need(label['success']==meta['terminal_success'], 'raw and recorded success differ')
        result.append(row | {'outcome': label | {'observed_at_ns': path.stat().st_mtime_ns}})
    return result


def cpu_replay(run):
    from .core import load_jsonl, read_rows, validate_grid, validate_record
    from .models import predict_records
    from .readout import BASE, fit, load_predictor
    from .report import write_report
    from .split import load_split
    from .statistics import evaluate_predictions
    directory=run/'cpu_replay'; directory.mkdir()
    prefile=run/'preexecution.jsonl'; pre=load_jsonl(prefile,pre_only=True); input_hash=file_sha256(prefile)
    protocol_hash=file_sha256(Path(__file__).with_name('protocol.json'))
    allocation=load_split(run/'split.json',pre,input_sha256=input_hash,protocol_sha256=protocol_hash)
    held_out={group for group,value in allocation['assignments'].items() if value=='test'}
    model_path=fit(run,BASE,output_dir=directory); predictor=load_predictor(model_path,None,BASE,allocation,input_hash,protocol_hash)
    selected=[row for row in pre if row.source_group in held_out]
    predictions=predict_records(selected,predictor,protocol_hash=protocol_hash,input_file_sha256=input_hash)
    from .ledger import freeze_predictions_before_outcomes, verify_prediction_before_outcome
    freeze_predictions_before_outcomes(predictions,directory/'predictions.jsonl',directory/'predictions.jsonl.ledger.jsonl')
    refs=json.loads((run/'references.json').read_bytes())['states']
    historical_rows=replay_outcomes(run,[row.raw for row in selected],held_out,refs)
    labels=[validate_record(row,require_outcome=True) for row in historical_rows]; validate_grid(labels,set(range(4)),3)
    verify_prediction_before_outcome(predictions,directory/'predictions.jsonl.ledger.jsonl',labels,require_real_time=False)
    result=evaluate_predictions(labels,predictions,evaluation_repeats={2,3},selection_repeat_ids={0,1})
    result.update(status='development_historical_replay',adapter=BASE,source_groups=len(held_out),states=len({row.state_id for row in selected}),
                  model_sha256=file_sha256(model_path),input_sha256=input_hash,protocol_sha256=protocol_hash,
                  active_generation={'status':'not_tested','reason':'new actions do not yet have measured continuations'})
    write_report(result,directory/'report.md'); save(run/'cpu_replay_analysis.json',result)


def task_embedding_hash(chain, task):
    import hashlib
    root=chain.parent/'libero_spatial_action_consequence_20261116'
    manifest=json.loads((chain/'stage0/candidates.json').read_bytes())
    matches=[row for row in manifest if row['task']==task]
    need(matches,'task absent from frozen candidate index')
    with h5py.File(matches[0]['raw']['path'],'r') as handle:
        meta=json.loads(handle.attrs['metadata'])
    return hashlib.sha256(meta['language'].encode()).hexdigest()
