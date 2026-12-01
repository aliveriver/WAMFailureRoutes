"""Read-only independent Stage 2 execution audit. Stdout JSON; stderr progress."""
from bisect import bisect_right
from collections import Counter, defaultdict
from datetime import datetime, timezone, timedelta
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sys

import h5py
import numpy as np


CHAIN = Path('/srv/wam/data/WAMFailureRoutes/headroom_event_chain_20261123')
STAGE = CHAIN / 'stage2'
PHYS = ('sim_state', 'proprio', 'object_pose', 'finger_contacts', 'controller_json')
CAM = ('primary_image', 'wrist_image')
OUTCOMES = ('success', 'done', 'returned_done')
PARTS = {'fit', 'validation', 'development', 'calibration'}
TOTAL = Counter()
PASS = Counter()
EXAMPLES = defaultdict(list)


def read(path):
    return json.loads(path.read_bytes())


def check(name, ok, key):
    TOTAL[name] += 1
    if bool(ok):
        PASS[name] += 1
    elif len(EXAMPLES[name]) < 12:
        EXAMPLES[name].append(key)


def digest(value):
    return sha256(value).hexdigest()


def sig(value):
    if isinstance(value, (bytes, str)):
        return digest(value if isinstance(value, bytes) else value.encode())
    value = np.asarray(value)
    assert value.dtype.kind != 'O'
    return digest(value.tobytes())


def same(left, right):
    left, right = np.asarray(left), np.asarray(right)
    if left.shape != right.shape or left.dtype != right.dtype:
        return False
    return bool(np.array_equal(left, right)) if left.dtype.kind in 'OSU' else left.tobytes() == right.tobytes()


def verified(path, base):
    assert path.resolve().is_relative_to(base.resolve()) and 'test' not in path.parts
    return path


def stamp(time):
    return datetime.fromtimestamp(time, timezone(timedelta(hours=8))).isoformat(timespec='seconds')


def seeds(row):
    decision, group, rep = row['decision_step'], row['source_group'], row['repetition']
    return [{'absolute_step': step, 'seed': int(digest(json.dumps([20261116, group, [decision, step, 'rep', rep]],
            separators=(',', ':')).encode())[:8], 16)} for step in range(decision+16, 220, 16)]


def key(row):
    return (row['state_id'], row['offset_slot'], row['repetition'])


def check_b(index, states):
    signed, norms, axes, pair_info = [], [], defaultdict(list), []
    for state in states:
        for slot in range(1, 7):
            pair = [CHAIN / index[state, slot, rep]['expected_path'] for rep in (1, 2)]
            for rep, offset in enumerate(pair, 1):
                with h5py.File(offset, 'r') as left, h5py.File(CHAIN / index[state, 0, rep]['expected_path'], 'r') as right:
                    rotation = np.asarray(json.loads(left.attrs['metadata'])['robot_base_to_world_rotation'])
                    displacement = (left['truth/proprio'][16, 2:5] - right['truth/proprio'][16, 2:5]) * 100
                    axis = (slot - 1) // 2
                    projection = float((rotation.T @ displacement)[axis] * (1 if slot % 2 else -1))
                    signed.append(projection); norms.append(float(np.linalg.norm(displacement))); axes['xyz'[axis]].append(projection)
                    for field in PHYS + CAM:
                        check('B_native_frame0.'+field, same(left['truth/'+field][0], right['truth/'+field][0]), [state, slot, rep])
            with h5py.File(pair[0], 'r') as left, h5py.File(pair[1], 'r') as right:
                changes = {}
                for field in PHYS + CAM + OUTCOMES + ('full_executed',):
                    name = 'actions/'+field if field == 'full_executed' else 'truth/'+field
                    first = 16 if field in OUTCOMES or field == 'full_executed' else 17
                    one, two = left[name][:first], right[name][:first]
                    check('B_r12_prefix_equal.'+field, same(one, two), [state, slot])
                    check('B_r12_post_different.'+field, not same(left[name][first:], right[name][first:]), [state, slot])
                    if field in CAM and not same(one,two):
                        absdiff = np.abs(one.astype('int16')-two.astype('int16'))
                        changes[field] = {'frames': np.where(absdiff.max(axis=(1,2,3))!=0)[0].tolist(),
                                          'changed_channels': int(np.count_nonzero(absdiff)), 'max_lsb': int(absdiff.max())}
                if changes: pair_info.append({'state':state,'slot':slot,'changes':changes})
    return {'offsets':len(signed),'r12_pairs':12,'signed_median_cm':float(np.median(signed)),
            'range_cm':[min(signed),max(signed)],'n_inside_window':sum(3.5<=v<=6.5 for v in signed),
            'euclidean_median_cm':float(np.median(norms)),'axis_median_cm':{a:float(np.median(v)) for a,v in axes.items()},
            'prefix_image_exceptions':pair_info}


def main():
    manifest, proto = read(STAGE/'offset_manifest.json'), read(STAGE/'protocol.json')
    psha = digest((STAGE/'protocol.json').read_bytes())
    native_root = CHAIN.parent / 'libero_spatial_action_consequence_20261116'
    index = {key(row):row for row in manifest['entries']+manifest['extension_entries']}
    assert len(index)==3920 and {row['partition'] for row in index.values()} <= PARTS
    expected = {str((CHAIN / row['expected_path']).relative_to(STAGE/'runs')) for row in index.values() if row['offset_slot']}
    paths = {str(path.relative_to(STAGE/'runs')) for path in (STAGE/'runs').rglob('*') if path.is_file()}
    check('offset_disk_exact', paths==expected|{str(Path(name).with_suffix('.json')) for name in expected}, '')
    runlogs, stamps = {}, {}
    for path in sorted((STAGE/'worker').glob('*/logs/model_queries.jsonl')):
        lines = [json.loads(line) for line in path.read_text().splitlines()]
        parent = lines[0]['parent_job_id']; assert all(line['parent_job_id']==parent for line in lines) and parent not in runlogs
        runlogs[parent] = lines; stamps[parent] = [datetime.fromisoformat(line['time']).timestamp() for line in lines]
        assert stamps[parent]==sorted(stamps[parent])
    cp = {}
    for file in sorted((STAGE/'checkpoints').glob('*.json')):
        for entry in read(file).get('cells',[]):
            cell = tuple(entry['cell']); assert cell not in cp
            cp[cell] = entry
    check('checkpoint_exact', set(cp)=={k for k in index if k[1]}, '')
    chosen_b = [v['state_id'] for v in proto['check_states']]
    b = check_b(index,chosen_b)
    usage = defaultdict(set); source_prefix_cache={}; attempts=Counter(); check_times = {}
    native_bytes=offset_bytes=source_bytes=0; read_cells=0; histories=Counter(); imagesample=Counter(); obs_states=set()
    all_r1_lengths=defaultdict(list); r0_disagreement=Counter(); r0_max_proprio=0.0
    for sid in sorted({cell[0] for cell in index}):
        row0=index[sid,0,1]; assert row0['partition'] in PARTS
        source_path=verified(Path(row0['source_hdf5']),native_root)
        source_bytes_data=source_path.read_bytes(); source_bytes+=len(source_bytes_data)
        check('r0_source_sha',digest(source_bytes_data)==row0['source_hdf5_sha256'],sid)
        with h5py.File(BytesIO(source_bytes_data),'r') as old:
            source_meta=json.loads(old.attrs['metadata']); base=old['actions/executed_actions'][:]; orig_proprio=old['truth/proprio'][0]; orig_sim=old['truth/sim_state'][0]; r0_img={name:sig(old['model_input/'+name][()]) for name in CAM}
        del source_bytes_data
        check('r0_metadata_identity',all(source_meta.get(name)==row0[name] for name in ('candidate_id','source_group','decision_step','partition','task','state_id')) and source_meta['candidate_slot']==0,sid)
        with np.load(verified(CHAIN/row0['source_npz'],CHAIN/'stage1/inputs'),allow_pickle=False) as pack:
            check('r0_input_block',same(base,pack['executed_actions']) and sig(base)==row0['source_block_sha256'],sid)
        prefix=source_meta['prefix']; prefixpath=verified(Path(prefix['actions_file']),native_root)
        if prefixpath not in source_prefix_cache:
            buf=prefixpath.read_bytes();
            with np.load(BytesIO(buf),allow_pickle=False) as data: source_prefix_cache[prefixpath]=(digest(buf),data['actions'].copy(),data['sim_states'].copy())
        prefhash, prefactions, prefstate = source_prefix_cache[prefixpath]; decision=row0['decision_step']; steps=220-decision
        check('r0_prefix_hash',prefhash==prefix['actions_sha256'],sid)
        for rep in range(1,9):
            native_fields={}; native16=None
            for slot in range(7):
                row=index[sid,slot,rep]; cell=[sid,slot,rep]; fp=verified(CHAIN/row['expected_path'], CHAIN/('stage1/runs' if slot==0 else 'stage2/runs'))
                data=fp.read_bytes(); hx=digest(data); sc=read(fp.with_suffix('.json'))
                if slot: offset_bytes+=len(data)
                else: native_bytes+=len(data)
                kind='offset' if slot else 'native'
                check(kind+'_hdf5_sha',hx==sc['data_sha256'],cell)
                check(kind+'_hdf5_bytes',len(data)==sc['bytes'],cell)
                reported_path=Path(sc['data_file'])
                check(kind+'_sidecar_absolute_path',reported_path.is_absolute() and reported_path==fp,cell)
                check(kind+'_sidecar_resolved_path',(fp==reported_path if reported_path.is_absolute() else fp==CHAIN/('stage2' if slot else 'stage1')/reported_path),cell)
                if slot: check('checkpoint_hash_bytes',hx==cp[tuple(cell)]['sha256'] and len(data)==cp[tuple(cell)]['bytes'] and row['expected_path']==cp[tuple(cell)]['file'],cell)
                with h5py.File(BytesIO(data),'r') as handle:
                    md=json.loads(handle.attrs['metadata']); qq=seeds(row); act=handle['actions/full_executed'][:]
                    check(kind+'_sidecar_payload', md=={k:v for k,v in sc.items() if k not in ('data_file','data_sha256','bytes')},cell)
                    check(kind+'_metadata',all(md[k]==row[k] for k in ('candidate_id','state_id','source_group','decision_step','partition','task','repetition')) and md['candidate_slot']==0 and md.get('offset_slot',0)==slot and md['repeat_id']==fp.stem and md['termination']=='horizon' and md['steps']==steps,cell)
                    check(kind+'_seeds',md['continuation']==qq and md['seed']==qq[0]['seed']==row['seed'],cell)
                    check(kind+'_prefix',prefhash==md['prefix_actions_sha256'] and same(handle['actions/prefix'][:],prefactions[:decision]),cell)
                    check(kind+'_start_vs_archived_prefix',same(handle['truth/sim_state'][0],prefstate[decision]),cell)
                    check(kind+'_policy_input_time0_proprio',same(handle['model_input/proprio'][()],handle['truth/proprio'][0]),cell)
                    block=base.copy()
                    if slot:
                        axis=(slot-1)//2; block[:,axis]+=proto['kappa_per_axis']['xyz'[axis]]*(1 if slot%2 else -1); np.clip(block,-1,1,out=block)
                    check(kind+'_blocks',same(handle['actions/executed_actions'][:],block) and same(act[:16],block) and sig(block)==row['block_sha256'] and same(handle['model_input/actions'][:],block.astype('float32')),cell)
                    check(kind+'_full_bounded_action_shape',act.shape==(steps,7) and act.dtype==np.float64 and np.isfinite(act).all() and np.max(abs(act))<=1,cell)
                    frames=sorted(set(range(17))|set(range(16,steps+1,16))|{steps}); fields={'sim_state':(92,),'proprio':(9,),'object_pose':(7,),'finger_contacts':(2,),'controller_json':()}
                    check(kind+'_all_shapes',all(handle['truth/'+field].shape==(steps+1,)+size for field,size in fields.items()) and all(handle['truth/'+field].shape==(steps,) and handle['truth/'+field].dtype==np.bool_ for field in OUTCOMES) and frames==handle['truth/image_steps'][:].tolist() and all(handle['truth/'+img].shape==(len(frames),224,224,3) and handle['truth/'+img].dtype==np.uint8 for img in CAM),cell)
                    check(kind+'_t16_physical_values',all(same(handle['truth/t_plus_16/'+field][()],handle['truth/'+field][16]) for field in ('sim_state','proprio','object_pose','finger_contacts')),cell)
                    start={n:sig(handle['truth/'+n][0]) for n in PHYS}; start.update({n:sig(handle['model_input/'+n][()]) for n in CAM})
                    if not slot:
                        native_fields=start; native16=handle['truth/proprio'][16,2:5]
                        if rep==1:
                            matched=same(orig_proprio,handle['truth/proprio'][0]); check('old_r0_vs_native_frame0_proprio',matched,sid)
                            if not matched: r0_disagreement[row['layer']]+=1
                            r0_max_proprio=max(r0_max_proprio,float(np.abs(orig_proprio-handle['truth/proprio'][0]).max()))
                            check('old_r0_vs_native_frame0_sim_state',same(orig_sim,handle['truth/sim_state'][0]),sid)
                            check('old_r0_vs_native_frame0_images',all(start[n]==r0_img[n] for n in CAM),sid)
                        continue
                    check('offset_matches_native_frame0_physical',all(native_fields[n]==start[n] for n in PHYS),cell)
                    for field in CAM: check('offset_matches_native_model_frame0_'+field,native_fields[field]==start[field],cell)
                    check('offset_protocol_source',md['stage2_protocol_sha256']==psha and md['native_slot0_reference']==index[sid,0,rep]['expected_path'] and md['xml_provenance']['source_xml_sha256']==source_meta['source']['xml_sha256'],cell)
                    if rep==1:
                        rotation=np.asarray(md['robot_base_to_world_rotation']); delta=(handle['truth/proprio'][16,2:5]-native16)*100
                        axis=(slot-1)//2; signed=float((rotation.T@delta)[axis])*(1 if slot%2 else -1)
                        all_r1_lengths[row['layer']].append(signed)
                    job=md['attempt_id']; attempts[job]+=1; end=bisect_right(stamps[job],fp.stat().st_mtime); line_ix=list(range(end-len(qq),end)); log=runlogs[job]
                    link_ok=min(line_ix)>=0 and all(log[idx]['request']['seed']==q['seed'] and log[idx]['request']['language']==row['task'].replace('_',' ') for idx,q in zip(line_ix,qq))
                    check('trajectory_to_model_log_seeds',link_ok,cell)
                    if link_ok:
                        for count,(rel,idx) in enumerate(zip(range(16,steps,16),line_ix)):
                            check('model_reply_nonreused',idx not in usage[job],cell+[rel]); usage[job].add(idx)
                            req=log[idx]; out=verified(Path(req['request']['output']),STAGE/'worker'); output=out.read_bytes()
                            with np.load(BytesIO(output),allow_pickle=False) as output_npz: output_actions=output_npz['executed_actions']; preclip=output_npz['raw_actions']
                            check('actual_continuation_actions_match_logged_output',digest(output)==req['output_sha256'] and same(output_actions,np.clip(preclip,-1,1)) and same(act[rel:rel+16],output_actions[:min(16,steps-rel)]),cell+[rel]); check('frozen_reply_flags',req['reply']['optimizer_updates']==0 and req['reply']['frozen_parameters_unchanged'] is True,cell+[rel])
                            if slot==1 and rep==1 and count==0:
                                obs_states.add(sid); imagesample[row['layer']]+=1; obs=verified(Path(req['request']['observation']),STAGE/'worker'); buf=obs.read_bytes()
                                with np.load(BytesIO(buf),allow_pickle=False) as pack:
                                    check('sample_recorded_obs_to_query',digest(buf)==req['input_sha256'] and set(pack.files)==set(CAM)|{'proprio'} and same(pack['proprio'],handle['truth/proprio'][rel]) and all(same(pack[n],handle['truth/'+n][frames.index(rel)]) for n in CAM),cell+[rel])
                    histories[row['task']]+=1; read_cells+=1
                del data
        if read_cells%480==0: print('offset files verified:',read_cells,file=sys.stderr,flush=True)
    for checkpoint in ('B','C','D'):
        inf=read(STAGE/'checkpoints'/f'{checkpoint}.json'); check_times[checkpoint]={k:inf[k] for k in ('started_at','gpu_finished_at','new_verified')}
    for name in ('protocol.json','physical_B.json','screening.json'): check_times[name]={'mtime':stamp((STAGE/name).stat().st_mtime)}
    r1_displacements={layer:{'count':len(values),'quantiles_cm':np.quantile(values,[0,.1,.5,.9,1]).tolist(),
                            'inside_window':sum(3.5<=value<=6.5 for value in values)} for layer,values in all_r1_lengths.items()}
    print(json.dumps({'protocol_sha256':psha,'manifest_sha256':digest((STAGE/'offset_manifest.json').read_bytes()),'B':b,'counts':{k:[PASS[k],TOTAL[k]] for k in TOTAL},'mismatch_examples':EXAMPLES,'timing':check_times,'attempts':attempts,'layers_sampled_inputs':imagesample,'unique_input_sample_states':len(obs_states),'tasks':histories,'unique_prefixes':len(source_prefix_cache),'posthoc_r1_displacements':r1_displacements,'old_r0_vs_native_proprio_mismatches_by_layer':r0_disagreement,'old_r0_vs_native_proprio_max_abs_multiunit':r0_max_proprio,'hash_bytes':{'offset_hdf5':offset_bytes,'native_hdf5':native_bytes,'r0_source_hdf5':source_bytes},'log_counts':{k:[len(usage[k]),len(v)] for k,v in runlogs.items()}},ensure_ascii=True,indent=2))


if __name__=='__main__':
    main()
