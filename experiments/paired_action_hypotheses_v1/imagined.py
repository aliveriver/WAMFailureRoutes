"""Real external-action Cosmos forecast. Only reads the three starting sensors and the given action."""
import copy
import json
import sys

import h5py
import numpy as np

from .core import file_sha256, sha256
from .historical import need, save
from .readout import CURRENT, WAM, visible
from .server_deps import LEGACY


def rgb_difference(future, current):
    for value in (future, current):
        need(value.shape == (2,224,224,3) and value.dtype == np.uint8, 'invalid dual-camera RGB')
    return ((future.astype(float)-current)/255).reshape(2,4,56,4,56,3).mean((2,4)).ravel().tolist()


def current_rgb(images):
    return (images.astype(float)/255).reshape(2,4,56,4,56,3).mean((2,4)).ravel().tolist()


def imagine(runtime, observation, action, language):
    import torch
    from diagnosis_runtime import FUTURE_KEYS
    from cosmos_policy.models.policy_text2world_model import replace_latent_with_action_chunk
    cfg, model, _, stats, utils = runtime
    low, high = np.asarray(stats['actions_min']), np.asarray(stats['actions_max'])
    normalized = np.clip(2*(action-low)/np.maximum(high-low, 1e-8)-1,-1,1)
    with torch.inference_mode():
        base = utils.get_action(cfg,model,stats,observation,language,seed=195,randomize_seed=False,
                 num_denoising_steps_action=5,generate_future_state_and_value_in_parallel=False)
        batch = copy.deepcopy(base['data_batch']); latent = base['generated_latent']; slot = int(batch['action_latent_idx'].item())
        proposal = torch.as_tensor(normalized[None],device=latent.device,dtype=latent.dtype)
        injected = replace_latent_with_action_chunk(latent.clone(),proposal,batch['action_latent_idx'])
        expected = injected[:,:,slot].clone(); future_slots = [int(base['latent_indices'][key]) for key in FUTURE_KEYS if int(base['latent_indices'][key])>=0]
        calls = dict(denoise_calls=0, actual_dit_calls=0); denoise = model.denoise
        def check_condition(xt, sigma, condition):
            mask = condition.condition_video_input_mask_B_C_T_H_W
            need(condition.use_video_condition and torch.equal(condition.gt_frames[:,:,slot],expected.to(condition.gt_frames))
                 and mask[:,:,slot].min().item()==1 and mask[:,:,future_slots].max().item()==0,'future did not consume proposed action or saw future truth')
            calls['denoise_calls'] += 1
            return denoise(xt,sigma,condition)
        def check_network(module,args,kwargs):
            actual = kwargs['x_B_C_T_H_W'][:,:,slot]
            need(torch.equal(actual,(expected/model.config.sigma_data).to(actual)), 'actual DiT input ignored proposed action')
            calls['actual_dit_calls'] += 1
        model.denoise = check_condition; hook = model.net.register_forward_pre_hook(check_network,with_kwargs=True)
        try:
            forecast = utils.get_future_state_prediction(cfg,model,data_batch=batch,generated_latent_with_action=injected,
                 orig_clean_latent_frames=base['orig_clean_latent_frames'].clone(),**{key:base['latent_indices'][key] for key in FUTURE_KEYS},
                 seed=195,num_denoising_steps_future_state=1)
        finally:
            hook.remove(); model.denoise=denoise
        need(min(calls.values())>0, 'no model-path evidence')
        rgb = np.stack([np.asarray(forecast['future_image_predictions'][key]) for key in ('future_image','future_wrist_image')])
    return rgb,calls


def cache_futures(run, *, smoke=False):
    import torch
    sys.path[:0] = [str(LEGACY/'scripts'), str(LEGACY/'third_party/cosmos-policy')]
    from model_runtime import load_runtime
    refs = json.loads((run/'references.json').read_bytes())['states']
    first_task=next(iter(refs.values()))['task'].replace('_',' ')
    runtime = load_runtime(task=next(iter(refs.values()))['task'],language=first_task); model = runtime[1]; model.eval(); model.requires_grad_(False)
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
    versions = [(param,param._version) for param in model.parameters()]; cache = run/'futures'; cache.mkdir(exist_ok=True)
    rows = []; current_rows=[]; queue = [(sid,slot,ref) for sid,state in sorted(refs.items()) for slot,ref in enumerate(state['candidates'])]
    for sid,slot,ref in (queue[:2] if smoke else queue):
        inp = run/'inputs'/f'{sid}_{slot}.h5'; need(file_sha256(inp)==ref['input_sha256'],'changed model source')
        path = cache/f'{sid}_{slot}.npz'; record = cache/f'{sid}_{slot}.json'; state = refs[sid]; language=state['task'].replace('_',' ')
        with h5py.File(inp,'r') as handle:
            need(set(handle)=={'actions','primary_image','wrist_image','proprio'}, 'input file must not contain results')
            action=handle['actions'][:]; observation={name: handle[name][:] for name in ('primary_image','wrist_image','proprio')}
        pre = {'action':action.tolist(),'model_input':{'observation':{'proprio':observation['proprio'].tolist(),
              'sensor_file_sha256':file_sha256(inp), 'task_sha256':__import__('hashlib').sha256(language.encode()).hexdigest()},'language':language}}
        identity = dict(state_id=sid, source_group=state['source_group'], candidate_id=ref['candidate_id'], visible_sha256=visible(pre), input_sha256=ref['input_sha256'],
                        task_sha256=__import__('hashlib').sha256(language.encode()).hexdigest())
        if not record.exists():
            need(not path.exists(), f'uncommitted predicted image {path}')
            rgb, calls = imagine(runtime,observation,action,language)
            need(all(not param.requires_grad and param._version==version for param,version in versions),'Cosmos parameters changed')
            with path.open('xb') as stream: np.savez_compressed(stream,rgb=rgb)
            save(record,identity | calls | {'rgb_file_sha256':file_sha256(path)})
        item = json.loads(record.read_bytes()); need(all(item[key]==value for key,value in identity.items()) and item['rgb_file_sha256']==file_sha256(path),'forecast cache differs')
        cameras=np.stack([observation[name] for name in ('primary_image','wrist_image')]); initial=current_rgb(cameras)
        with np.load(path,allow_pickle=False) as archive: future_features = rgb_difference(archive['rgb'], cameras)
        current_rows.append(identity | {'features':initial}); rows.append(item | {'features':initial+future_features})
    if not smoke:
        need(len(rows)==210,'future grid is incomplete')
        save(run/'features.json',{'adapter':WAM,'schema':'imagined-minus-current-two-rgb-4x4-v1','records':rows})
        save(run/'current_features.json',{'adapter':CURRENT,'schema':'current-two-rgb-4x4-v1','records':current_rows})
    print('PAIRED_PEAK_RESERVED '+str(torch.cuda.max_memory_reserved()),flush=True)


def verify_cache(run):
    from .readout import load_features
    table=load_features(run/'features.json'); current=load_features(run/'current_features.json',CURRENT); refs=json.loads((run/'references.json').read_bytes())['states']; used=set()
    for sid,state in refs.items():
        for slot,ref in enumerate(state['candidates']):
            key=(state['source_group'],sid,ref['candidate_id']); item=table[key]; source=run/'inputs'/f'{sid}_{slot}.h5'
            raw=run/'futures'/f'{sid}_{slot}.npz'; receipt=json.loads(raw.with_suffix('.json').read_bytes())
            need(receipt=={name:value for name,value in item.items() if name!='features'} and file_sha256(raw)==receipt['rgb_file_sha256']
                 and file_sha256(source)==ref['input_sha256']==receipt['input_sha256'],'forecast evidence changed')
            with np.load(raw,allow_pickle=False) as archive, h5py.File(source,'r') as handle:
                cameras=np.stack([handle[name][:] for name in ('primary_image','wrist_image')]); initial=current_rgb(cameras)
                need(current[key]['features']==initial and initial+rgb_difference(archive['rgb'],cameras)==item['features'], 'features do not match raw RGB')
            used.add(key)
    need(set(table)==set(current)==used,'unexpected forecast records')
