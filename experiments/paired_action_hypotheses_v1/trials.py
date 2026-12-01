"""Freeze the trial grid before acquisition; score only revisitable physical evidence."""
import json
import time
from functools import lru_cache
from pathlib import Path

import h5py
import numpy as np

from .core import file_sha256, load_jsonl, package_code_sha256, read_rows, sha256, validate_grid, validate_record
from .historical import CHAIN, checked_json, need, observed, save
from .ledger import bind_candidates, freeze_prediction_rows, verify_candidate_before_outcome, verify_prediction_before_outcome
from .readout import BASE, CURRENT, WAM
from .split import load_split
from .statistics import compare_generation_methods, evaluate_predictions, load_generation_outcomes

PROTOCOL = Path(__file__).with_name('protocol.json')
ARMS = ('event_repair', 'blind_offset', 'random_edit', 'native', 'unchanged')
SCORE_REPAIR_RUN = CHAIN.parent/'paired_action_study_runs'/'paired_20261128_reviewed_v1'
SCORE_REPAIR_PLAN = '7ef80accb65702780ccd77b244b28138612e45ebc2dffe01441c38ca496a2d8e'
SCORE_REPAIR_PRODUCER = 'cd5d14c9874f2c6bd00817c82b91b579fc9b29334f2bfff700a132da86327327'
SCORE_REPAIR_CODE_FILE = Path(__file__).with_name('score_repair_code.sha256')


def fixed_cli(*args):
    from .cli import main
    need(main(list(map(str,args))) == 0, f'fixed entry failed: {args[0]}')


def freeze(run):
    from .imagined import verify_cache
    from .readout import fit
    prefile = run/'preexecution.jsonl'
    pre = load_jsonl(prefile, pre_only=True)
    allocation = load_split(run/'split.json', pre, input_sha256=file_sha256(prefile),
                            protocol_sha256=file_sha256(PROTOCOL))
    verify_cache(run)
    from .readout import load_features
    current=load_features(run/'current_features.json',CURRENT); futures=load_features(run/'features.json',WAM)
    need(set(current)==set(futures)=={row.candidate_key for row in pre},
         'prediction split/cache coverage differs')
    for adapter,feature_path in ((BASE,None),(CURRENT,run/'current_features.json'),(WAM,run/'features.json')):
        extra = ('--features',feature_path) if feature_path else ()
        model = fit(run,adapter,feature_path)
        fixed_cli('predict','--input',prefile,'--protocol',PROTOCOL,'--split',run/'split.json','--partition','test',
                  '--adapter',adapter,'--model',model,*extra,'--output',run/(adapter+'.jsonl'))
    fixed_cli('freeze-candidates','--input',prefile,'--protocol',PROTOCOL,'--split',run/'split.json',
              '--predictions',run/(WAM+'.jsonl'),'--output',run/'candidates.jsonl','--method','all','--offset-calibration',run/'calibration.json')
    pre, allocation, predictions, candidates = read_bindings(run)
    grid = make_trial_grid(pre, allocation, candidates)
    bound = ['references.json','preexecution.jsonl','split.json','calibration.json','training.jsonl','features.json','current_features.json','candidates.jsonl',
             'candidates.jsonl.ledger.jsonl',*(adapter+suffix for adapter in (BASE,CURRENT,WAM) for suffix in ('.json','.jsonl','.jsonl.ledger.jsonl'))]
    bound.extend(str(path.relative_to(run)) for directory in ('inputs','futures') for path in sorted((run/directory).iterdir()) if path.is_file())
    files = {name:file_sha256(run/name) for name in bound}
    return save(run/'frozen_trials.json',dict(protocol_sha256=file_sha256(PROTOCOL),code_sha256=package_code_sha256(),
             files=files, cells=grid, frozen_at_ns=time.time_ns(), status='development_only'))


def make_trial_grid(pre, allocation, candidates):
    scoring = sorted({(row.source_group,row.state_id) for row in pre
                      if allocation['assignments'][row.source_group]=='test'})
    parents = {(row.source_group,row.state_id,row.candidate_slot):row for row in pre if row.repeat_id==0}
    generated = {(item['source_group'],item['state_id'],item['method']):item for item in candidates}
    grid = []
    for group,sid in scoring:
        for slot in range(3):
            row = parents[group,sid,slot]
            grid.extend(cell(group,sid,'pool'+str(slot),row.candidate_id,row.action.tolist(),rep) for rep in range(4))
        for method in ARMS:
            candidate = generated[group,sid,method]
            grid.extend(cell(group,sid,method,candidate['candidate_id'],candidate['action'],rep) for rep in range(4))
    test_source_count=sum(value=='test' for value in allocation['assignments'].values())
    need(len({row['id'] for row in grid})==len(scoring)*32 and len(scoring)==14 and
         len({group for group,_ in scoring})==8 and test_source_count==8,
         f'unexpected test grid: states={len(scoring)}, sources={len({group for group,_ in scoring})}, '
         f'test_source_assignments={test_source_count}, trials={len(grid)}')
    return grid


def cell(group,sid,arm,candidate_id,action,rep):
    return dict(id=f'{sid}__{arm}__r{rep}',source_group=group,state_id=sid,arm=arm,candidate_id=candidate_id,
                action=action,action_sha256=sha256(action),repeat_id=rep)


def fresh_seed(group,decision,absolute,repeat_id):
    need(repeat_id in (0,1,2,3), 'unexpected new repetition')
    payload=json.dumps([20261116,group,[decision,absolute,'rep',9+repeat_id]],separators=(',',':'))
    return int(__import__('hashlib').sha256(payload.encode('utf-8')).hexdigest()[:8],16)


def read_bindings(run, *, producer_code_sha256=None):
    input_hash=file_sha256(run/'preexecution.jsonl'); protocol_hash=file_sha256(PROTOCOL)
    records=load_jsonl(run/'preexecution.jsonl',pre_only=True)
    allocation=load_split(run/'split.json',records,input_sha256=input_hash,protocol_sha256=protocol_hash)
    test_groups={group for group,partition in allocation['assignments'].items() if partition=='test'}
    test_records=[row for row in records if row.source_group in test_groups]
    predictions={}
    for adapter in (BASE,CURRENT,WAM):
        path=run/(adapter+'.jsonl'); rows=read_rows(path)
        freeze_prediction_rows(rows,test_records,protocol_hash=protocol_hash,input_hash=input_hash,
                               producer_code_sha256=producer_code_sha256)
        verify_prediction_before_outcome(rows,str(path)+'.ledger.jsonl',test_records)
        model_hash=file_sha256(run/(adapter+'.json'))
        need(all(row['prediction']['model_name']==adapter and row['prediction']['model_version']==model_hash for row in rows),'unbound fitted model')
        predictions[adapter]=rows
    candidates=read_rows(run/'candidates.jsonl')
    bind_candidates(candidates,records,predictions[WAM],protocol_hash,input_hash,
                    producer_code_sha256=producer_code_sha256)
    verify_candidate_before_outcome(candidates,[],run/'candidates.jsonl.ledger.jsonl')
    return records,allocation,predictions,candidates


def frozen(run, *, for_score=False):
    path=run/'frozen_trials.json'
    if for_score and run.resolve()==SCORE_REPAIR_RUN:
        need(package_code_sha256()==SCORE_REPAIR_CODE_FILE.read_text(encoding='ascii').strip(),
             'scoring code differs from the approved repair')
        grid=checked_json(path,SCORE_REPAIR_PLAN)
        producer=SCORE_REPAIR_PRODUCER
    else:
        grid=json.loads(path.read_bytes())
        producer=package_code_sha256()
    need(grid['protocol_sha256']==file_sha256(PROTOCOL) and grid['code_sha256']==producer, 'release changed after freeze')
    need(all(file_sha256(run/name)==digest for name,digest in grid['files'].items()),'frozen study input changed')
    return grid


def acquire(run, *, smoke=False):
    import os
    import controlled_runtime as runtime
    from .server_deps import REPO
    grid=frozen(run); refs=json.loads((run/'references.json').read_bytes())['states']; plan_hash=file_sha256(run/'frozen_trials.json')
    work=Path(os.environ['PAIRED_ATTEMPT_DIR'])
    for folder in ('logs','qa'): (work/folder).mkdir()
    context={'root':work,'repository':REPO,'plan':json.loads((REPO/'plans/libero_spatial_action_consequence_20261116.json').read_bytes()),
             'execution':json.loads((REPO/'plans/libero_spatial_action_consequence_20261116.execution.json').read_bytes())}
    rawdir=run/'raw'; rawdir.mkdir(exist_ok=True); policy=runtime.Policy(context)
    try:
        if smoke:
            selected = [next(item for item in grid['cells'] if item['arm']=='pool0' and item['repeat_id']==0),
                        next(item for item in grid['cells'] if item['arm']=='unchanged' and item['repeat_id']==0),
                        next(item for item in grid['cells'] if item['arm']=='event_repair' and item['repeat_id']==0),
                        next(item for item in grid['cells'] if item['arm']=='blind_offset' and item['repeat_id']==0)]
        else:
            selected = grid['cells']
        for trial in selected:
            path=rawdir/(trial['id']+'.h5'); side=path.with_suffix('.json')
            if side.exists():
                verify_raw(path,trial,refs[trial['state_id']],grid['frozen_at_ns'],plan_hash,run); continue
            need(not path.exists() and not path.with_suffix('.partial').exists(),f'uncommitted raw trial: {path}')
            simulate_cell(runtime,context,policy,run,path,trial,refs[trial['state_id']],plan_hash)
            if smoke:
                verify_raw(path,trial,refs[trial['state_id']],grid['frozen_at_ns'],plan_hash,run)
    finally:
        policy.close()
    if smoke:
        left,right=[rawdir/(trial['id']+'.h5') for trial in selected[:2]]
        with h5py.File(left,'r') as first,h5py.File(right,'r') as second:
            for name,count in [('actions/full_executed',16),('truth/object_z',17),('truth/finger_contacts',17),('truth/success',16)]:
                need(np.array_equal(first[name][:count],second[name][:count]),f'smoke: nondeterministic physical block: {name}')
        for trial in selected[2:]:
            with h5py.File(rawdir/(trial['id']+'.h5'),'r') as handle:
                need(handle['actions/full_executed'].shape[0] > 16 and
                     handle['truth/robot_eef_pos'].shape == (handle['truth/object_z'].shape[0],3),
                     f'smoke: generated candidate lacks executed action or EEF evidence: {trial["id"]}')


def simulate_cell(runtime,context,policy,run,path,trial,state,plan_hash):
    source_ref=state['original']; source_path=Path(source_ref['path'])
    need(source_path.resolve().is_relative_to(CHAIN.parent) and file_sha256(source_path)==source_ref['sha256'], 'reference source changed')
    with h5py.File(source_path,'r') as source_file: original=json.loads(source_file.attrs['metadata'])
    source,prefix=original['source'],original['prefix']; decision=state['decision_step']; horizon=220-decision
    need(source['source_group']==trial['source_group'] and source['partition']==state['partition'] and
         file_sha256(prefix['actions_file'])==prefix['actions_sha256'], 'source/prefix mismatch')
    env,obs,replay,_=runtime.replay_start(context,source,prefix,decision)
    first_step_ns=time.time_ns(); action=np.array(trial['action']); start_path=CHAIN/state['candidates'][0]['reference']
    queries=[]; controls=[]; successes=[]; heights=[]; contacts=[]
    try:
        body,mapping=runtime.physical_mapping(env,runtime.target_body_name(source)); initial=runtime.capture(env,obs,body,mapping)
        with h5py.File(start_path,'r') as original_file:
            need(np.array_equal(original_file['actions/prefix'][:], replay), 'restored action prefix mismatch')
            for name in ('sim_state','proprio','object_pose','finger_contacts','controller_json','primary_image','wrist_image'):
                actual=initial[name].encode() if name=='controller_json' else initial[name]
                need(np.array_equal(actual,original_file['truth/'+name][0]),f'{trial["id"]}: initial {name} differs')
        contacts.append(initial['finger_contacts']); heights.append(initial['object_pose'][2])
        eef_positions=[np.asarray(initial['proprio'][2:5])]
        robot=env.env.robots[0]
        base_rotation=env.sim.data.get_body_xmat(robot.robot_model.root_body).reshape(3,3).copy()
        queue=action
        query_folder=context['root']/'tmp/model_queries'/__import__('os').environ['CONTROLLED_JOB_ID']
        for step in range(horizon):
            if step>=16 and step%16==0:
                seed=fresh_seed(trial['source_group'],decision,decision+step,trial['repeat_id'])
                query_obs=runtime.observation(obs); queue=policy.actions(query_obs,state['task'].replace('_',' '),seed)['executed_actions']
                need(queue.shape==(16,7) and np.isfinite(queue).all() and abs(queue).max()<=1, 'invalid actual continuation')
                request=query_folder/f'{policy.counter:07d}_input.npz'; reply=query_folder/f'{policy.counter:07d}_output.npz'
                queries.append(dict(step=step,seed=seed,request=str(request.relative_to(run)),reply=str(reply.relative_to(run)),
                                    input_sha256=file_sha256(request),output_sha256=file_sha256(reply)))
            command=queue[step%16]; obs,_,_,_=env.step(command.tolist()); obs=runtime.refreshed_observation(env)
            need(not env.env.done, f'{trial["id"]}: early true termination')
            frame=runtime.capture(env,obs,body,mapping); controls.append(command); successes.append(bool(env.check_success()))
            contacts.append(frame['finger_contacts']); heights.append(frame['object_pose'][2])
            eef_positions.append(np.asarray(frame['proprio'][2:5]))
    finally:
        env.close()
    pose=np.stack(heights); temporary=path.with_suffix('.partial')
    with h5py.File(temporary,'x') as handle:
        handle.attrs['identity']=json.dumps({key:trial[key] for key in ('id','source_group','state_id','arm','candidate_id','repeat_id','action_sha256')} | {'plan':plan_hash})
        handle.attrs['first_step_ns']=first_step_ns; handle.attrs['observed_at_ns']=time.time_ns()
        handle.attrs['queries']=json.dumps(queries)
        action_group=handle.create_group('actions'); truth_group=handle.create_group('truth'); start_group=handle.create_group('start')
        action_group.create_dataset('full_executed',data=np.stack(controls))
        truth_group.create_dataset('finger_contacts',data=np.stack(contacts)); truth_group.create_dataset('object_z',data=pose)
        truth_group.create_dataset('robot_eef_pos',data=np.stack(eef_positions))
        truth_group.create_dataset('robot_base_to_world_rotation',data=base_rotation)
        truth_group.create_dataset('success',data=np.asarray(successes,dtype=bool)); start_group.create_dataset('sim_state',data=initial['sim_state'])
    temporary.rename(path); save(path.with_suffix('.json'),{'sha256':file_sha256(path),'bytes':path.stat().st_size})


@lru_cache(maxsize=16)
def model_receipts(log, size):
    records=read_rows(log); index={item['request']['output']:item for item in records}
    need(len(index)==len(records),'duplicate model-worker replies in log')
    return index


def verify_raw(path,trial,state,frozen_at,plan_hash,run,*,verify_queries=True):
    from .historical import measured
    side=json.loads(path.with_suffix('.json').read_bytes()); need(path.stat().st_size==side['bytes'] and file_sha256(path)==side['sha256'],f'raw changed: {path}')
    decision=state['decision_step']; horizon=220-decision
    with h5py.File(path,'r') as handle:
        identity=json.loads(handle.attrs['identity']); need(identity.pop('plan')==plan_hash and identity=={key:trial[key] for key in ('id','source_group','state_id','arm','candidate_id','repeat_id','action_sha256')},'crossed raw outcomes')
        observed_ns=int(handle.attrs['observed_at_ns']); need(frozen_at<int(handle.attrs['first_step_ns'])<=observed_ns,'data acquisition predates batch freeze')
        commands=handle['actions/full_executed'][:]; need(np.array_equal(commands[:16],trial['action']) and sha256(commands[:16].tolist())==trial['action_sha256'],'wrong executed candidate')
        queries=json.loads(handle.attrs['queries']); need([item['step'] for item in queries]==list(range(16,horizon,16)),'missing actual continuation query')
        for item in queries:
            step=item['step']; need(item['seed']==fresh_seed(trial['source_group'],decision,decision+step,trial['repeat_id']), 'unpaired continuation seed')
            if verify_queries:
                for field, digest in [('request','input_sha256'),('reply','output_sha256')]:
                    artifact=(run/item[field]).resolve(); need(artifact.is_relative_to(run.resolve()) and file_sha256(artifact)==item[digest],'actual model query files do not match')
                with np.load(run/item['reply'],allow_pickle=False) as reply:
                    need(np.array_equal(commands[step:step+16],reply['executed_actions'][:min(16,horizon-step)]),'continuation differed from logged model response')
                reply_file=run/item['reply']; attempt=reply_file.parents[3]
                log=attempt/'logs/model_queries.jsonl'; receipt=model_receipts(log,log.stat().st_size).get(str(reply_file))
                need(receipt and receipt['parent_job_id']==attempt.name and receipt['request']=={'output':str(reply_file),'observation':str(run/item['request']),
                     'language':state['task'].replace('_',' '),'seed':item['seed']} and receipt['input_sha256']==item['input_sha256']
                     and receipt['output_sha256']==item['output_sha256'] and receipt['reply']['frozen_parameters_unchanged'] is True
                     and receipt['reply']['optimizer_updates']==0,'query mismatched actual model worker receipt')
        contacts=handle['truth/finger_contacts'][:]; height=handle['truth/object_z'][:]
        if verify_queries:
            with h5py.File(CHAIN/state['candidates'][0]['reference'],'r') as reference:
                need(np.array_equal(handle['start/sim_state'][:],reference['truth/sim_state'][0]) and
                     np.array_equal(contacts[0],reference['truth/finger_contacts'][0]) and height[0]==reference['truth/object_pose'][0,2],'raw start evidence mismatch')
        eef=handle['truth/robot_eef_pos'][:]; rotation=handle['truth/robot_base_to_world_rotation'][:]
        need(eef.shape==(horizon+1,3) and np.isfinite(eef).all() and rotation.shape==(3,3) and
             np.isfinite(rotation).all() and np.allclose(rotation.T@rotation,np.eye(3),rtol=0,atol=1e-8),
             'invalid end-effector physical evidence')
        outcome=measured(contacts,height,commands,handle['truth/success'][:],state['rest_z'],horizon)
        physical=dict(eef_position_start_m=eef[0].tolist(),eef_position_step16_m=eef[16].tolist(),
                      robot_base_to_world_rotation=rotation.tolist())
    return outcome | {'observed_at_ns':observed_ns}, physical, [(item['request'],item['reply']) for item in queries]


def score(run):
    from .report import write_report
    grid=frozen(run,for_score=True); refs=json.loads((run/'references.json').read_bytes())['states']
    records,split,preds,candidates=read_bindings(run,producer_code_sha256=grid['code_sha256'])
    raw=run/'raw'; expected={row['id'] for row in grid['cells']}; need({p.name for p in raw.iterdir()}=={name+suffix for name in expected for suffix in ('.h5','.json')},'raw grid incomplete, extra or partial')
    source_states=set(); scoring={group for group,value in split['assignments'].items() if value=='test'}; pre={row.unit_key:row for row in records}
    pool=[]; generated=[]; requests=set(); physical={}; plan_hash=file_sha256(run/'frozen_trials.json')
    for trial in grid['cells']:
        group,sid,arm,rep=trial['source_group'],trial['state_id'],trial['arm'],trial['repeat_id']; source_states.add((group,sid))
        outcome,pose_evidence,queries=verify_raw(raw/(trial['id']+'.h5'),trial,refs[sid],grid['frozen_at_ns'],plan_hash,run)
        physical[(group,sid,rep,arm)]=pose_evidence
        need(not requests.intersection(queries),'model response reused across physical trials'); requests.update(queries)
        if arm.startswith('pool'):
            origin=pre[group,sid,trial['candidate_id'],int(arm[4:]),rep]; pool.append(validate_record(origin.raw | {'outcome':outcome},require_outcome=True))
        else:
            generated.append(dict(generated_candidate_id=trial['candidate_id'],source_group=group,state_id=sid,repeat_id=rep,success=outcome['success'],observed_at_ns=outcome['observed_at_ns']))
    validate_grid(pool,set(range(4)),3); need({row.unit_key for row in pool} == {row.unit_key for row in records if row.source_group in scoring}, 'scoring grid mismatch')
    verify_candidate_before_outcome(candidates,generated,run/'candidates.jsonl.ledger.jsonl')
    active=compare_generation_methods(load_generation_outcomes(generated,candidates,repeat_ids={2,3},
                                        available_repeat_ids=set(range(4)),expected_source_states=source_states))
    blind_by_axis={}
    blind_measurements=[]
    candidate_by_key={(item['source_group'],item['state_id'],item['method']):item for item in candidates}
    axis_vectors={'+x':np.asarray([1.,0.,0.]),'-x':np.asarray([-1.,0.,0.]),
                  '+y':np.asarray([0.,1.,0.]),'-y':np.asarray([0.,-1.,0.]),
                  '+z':np.asarray([0.,0.,1.]),'-z':np.asarray([0.,0.,-1.])}
    for group,sid in source_states:
        candidate=candidate_by_key[group,sid,'blind_offset']; axis=candidate.get('offset_axis')
        need(axis in axis_vectors,'blind-offset candidate is missing a physical axis')
        for repeat_id in (2,3):
            offset=physical[group,sid,repeat_id,'blind_offset']; native=physical[group,sid,repeat_id,'pool0']
            direction=axis_vectors[axis]; rotation=np.asarray(offset['robot_base_to_world_rotation'])
            offset_delta=np.asarray(offset['eef_position_step16_m'])-np.asarray(offset['eef_position_start_m'])
            native_delta=np.asarray(native['eef_position_step16_m'])-np.asarray(native['eef_position_start_m'])
            signed_cm=float((rotation@direction)@(offset_delta-native_delta)*100)
            blind_measurements.append({'source_group':group,'state_id':sid,'repeat_id':repeat_id,
                                       'axis':axis,'signed_displacement_cm':signed_cm})
            blind_by_axis.setdefault(axis,[]).append(signed_cm)
    signed_values=np.asarray([item['signed_displacement_cm'] for item in blind_measurements],dtype=float)
    physical_window_ok=bool(3.5<=np.median(signed_values)<=6.5)
    active['blind_offset_physical_displacement']={'status':'physical_window_pass' if physical_window_ok else 'physical_window_miss',
        'target_cm':5.0,'measurements':blind_measurements,
        'median_signed_cm':float(np.median(signed_values)),'median_absolute_cm':float(np.median(np.abs(signed_values))),
        'range_signed_cm':[float(signed_values.min()),float(signed_values.max())],
        'median_by_axis_cm':{axis:float(np.median(values)) for axis,values in sorted(blind_by_axis.items())},
        'within_preregistered_3_5_to_6_5_cm_window':physical_window_ok,
        'interpretation':'valid 5 cm calibrated control' if physical_window_ok else
            'not a validated 5 cm control; retain other method comparisons and label this arm as an uncalibrated action perturbation'}
    active['primary_repeats']=[2,3]
    active['action_changes']={method: {'eligible_states':len(source_states), 'nonidentical_states':sum(item['changed_elements']>0 for item in candidates if item['method']==method)} for method in ARMS}
    for adapter,rows in preds.items():
        verify_prediction_before_outcome(rows,run/(adapter+'.jsonl.ledger.jsonl'),[*pool,*[row for row in records if row.source_group not in scoring]])
        metrics=evaluate_predictions(pool,[row for row in rows if row['candidate_key'][0] in scoring],evaluation_repeats={2,3},selection_repeat_ids={0,1})
        repeat_scores={}
        for repeat_set,name in [({0,1},'selection'),({2,3},'evaluation'),({0,1,2,3},'all_repeats_descriptive')]:
            values=load_generation_outcomes(generated,candidates,repeat_ids=repeat_set,
                                            expected_source_states=source_states,
                                            available_repeat_ids={0,1,2,3})
            summary=compare_generation_methods(values)
            repeat_scores[name]={method:{'mean_success':summary[method]['mean_success'],
                  'source_cluster_ci95':summary[method]['source_cluster_ci95']} for method in ARMS}
        active['repeat_sensitivity']=repeat_scores
        metrics.update(status='development_new_continuations',adapter=adapter,source_groups=len(scoring),states=len(source_states),
                       raw_trials=len(expected),actual_nonreused_continuations=len(requests),plan_sha256=plan_hash,
                       acquisition_code_sha256=grid['code_sha256'],scoring_code_sha256=package_code_sha256(),
                       active_generation=active if adapter==WAM else {'status':'not_tested','reason':'H4 uses the prespecified Cosmos-guided generator only'})
        save(run/(adapter+'_analysis.json'),metrics); write_report(metrics,run/(adapter+'_report.md'))
