import os, sys, json, hashlib, subprocess, time
from pathlib import Path
import numpy as np
import torch, h5py

REPO=Path('/srv/wam/code/WAMFailureRoutes')
ROOT=Path('/srv/wam/data/WAMFailureRoutes/frozen_consequence_20261109')
OUT=ROOT/'independent_review'
sys.path.insert(0,str(REPO));os.chdir(REPO)
from consequence_readouts import ConsequenceReadout, ACTION, MATCHED
from consequence_data import ConsequenceData

def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for chunk in iter(lambda:f.read(4*1024*1024),b''):h.update(chunk)
    return h.hexdigest()
def load(n):return json.loads((ROOT/n).read_text())
device=os.environ['CUDA_VISIBLE_DEVICES']
snapshot=subprocess.check_output(['nvidia-smi'],text=True)
pids=subprocess.check_output(['nvidia-smi','-i',device,'--query-compute-apps=pid','--format=csv,noheader'],text=True).strip()
used=int(subprocess.check_output(['nvidia-smi','-i',device,'--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True).strip())
if pids or used>100:raise SystemExit('GPU occupied; no inference started')
torch.set_num_threads(4)
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cudnn.allow_tf32=False
torch.backends.cudnn.benchmark=False
torch.use_deterministic_algorithms(True)
started=time.monotonic()
report={'gpu':device,'gpu_snapshot_before':snapshot,'new_training':False,'test_opened':False,'runs':{},'failures':[]}
data=ConsequenceData().to('cuda')
assert sha(ROOT/'shared_cache.h5')==load('cache_status.json')['shared_cache_sha256']
report['cache_hash_verified']=True
training=load('training.json')
assert len(training)==24
for key,run in training.items():
    pool,name,seed_string=key.split('/');seed=int(seed_string)
    directory=ROOT/'runs'/pool/name/seed_string
    cp=directory/'checkpoint.pt';digest=sha(cp)
    assert digest==run['checkpoint_sha256']
    state=torch.load(cp,map_location='cpu',weights_only=False)
    assert state['step']==2000 and state['metadata']==run['metadata']
    for entry,filename in [('readout_code_sha256','consequence_readouts.py'),('data_code_sha256','consequence_data.py'),('training_code_sha256','consequence_train.py'),('protocol_sha256','consequence_protocol.yaml')]:
        assert state['metadata'][entry]==sha(REPO/filename)
    assert state['metadata']['schedule_sha256']==sha(ROOT/f'schedule_{pool}_{seed}.npz')
    steps={int(v['step'].item()) if isinstance(v['step'],torch.Tensor) else int(v['step']) for v in state['optimizer']['state'].values()}
    assert steps=={2000}
    events=[json.loads(x) for x in (directory/'train.jsonl').read_text().splitlines()]
    assert [e['step'] for e in events]==list(range(100,2001,100))
    assert all(np.isfinite(e['loss']) and np.isfinite(e['gradient_norm']) for e in events)
    torch.manual_seed(seed);model=ConsequenceReadout(name)
    before={k:p.detach().clone() for k,p in model.named_parameters()}
    model.load_state_dict(state['model'],strict=True)
    changed=sum(not torch.equal(before[k],p) for k,p in model.named_parameters())
    assert changed>0
    model=model.cuda().eval()
    fit=data.partition(pool,'fit');data.prepare_actions(fit)
    with np.load(ROOT/f'schedule_{pool}_{seed}.npz') as sch:
        assert sch['pairs'].shape==(2000,16) and sch['swaps'].shape==(2000,16)
        assert sch['pairs'].min()>=0 and sch['pairs'].max()<len(fit)
        swap_fraction=float(sch['swaps'].mean())
    fp=ROOT/'evaluation_predictions'/f'{pool}_{name}_{seed}.npz'
    with np.load(fp) as p:z={k:p[k].copy() for k in p.files}
    pair_index={p['pair_id']:p for p in data.partition(pool,'eval')}
    ids=z['candidate_ids'].tolist();pairids=z['pair_ids'].tolist()
    # Same complete batches as production; covers start, middle and end.
    cstarts=sorted({0,(len(ids)//32)*16,max(0,(len(ids)//16-1)*16)})
    pstarts=sorted({0,(len(pairids)//32)*16,max(0,(len(pairids)//16-1)*16)})
    cv=0.;pd=0.;branch=0.;swap=0.;equal=0.
    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
        for start in cstarts:
            value=model.independent_value(*data.candidate_batch(ids[start:start+16],name==ACTION)).float().cpu().numpy()
            cv=max(cv,float(np.max(np.abs(value-z['logits'][start:start+16]))))
        for start in pstarts:
            pairs=[pair_index[x] for x in pairids[start:start+16]]
            inputs,_=data.batch(pairs,action=name==ACTION)
            v1,v2,d=model(*inputs)
            pd=max(pd,float(np.max(np.abs(d.float().cpu().numpy()-z['preference'][start:start+16]))))
        cur,task,a,b=[x[:1] for x in inputs]
        v1,v2,d=model(cur,task,a,b)
        altered1=model(cur,task,a,b+0.2)[0];altered2=model(cur,task,a+0.2,b)[1]
        branch=max(float((v1-altered1).abs().max()),float((v2-altered2).abs().max()))
        swap=float((d+model(cur,task,b,a)[2]).abs().max())
        equal=float(model(cur,task,a,a)[2].abs().max())
    # No silent acceptance of numerical deviations; record for investigation.
    if max(cv,pd)>1e-6 or branch or swap or equal:report['failures'].append([key,cv,pd,branch,swap,equal])
    report['runs'][key]={'checkpoint_hash':digest,'optimizer_steps':sorted(steps),'log_steps':len(events),'changed_parameter_tensors':changed,'parameter_tensors':len(before),'train_first5_mean_loss':float(np.mean([e['loss'] for e in events[:5]])),'train_last5_mean_loss':float(np.mean([e['loss'] for e in events[-5:]])),'candidate_logits_max_error':cv,'pair_logits_max_error':pd,'branch_isolation_error':branch,'swap_error':swap,'identical_pair_error':equal,'swap_fraction':swap_fraction,'candidate_checks':sum(len(ids[s:s+16]) for s in cstarts),'pair_checks':sum(len(pairids[s:s+16]) for s in pstarts)}
    print(json.dumps({'run':key,'candidate_error':cv,'pair_error':pd,'updated_tensors':changed}),flush=True)
    del model,state,before
    torch.cuda.empty_cache()
report['seconds']=time.monotonic()-started
report['passed']=not report['failures']
OUT.mkdir(exist_ok=True)
(OUT/'server_weights_predictions.json').write_text(json.dumps(report,indent=2))
print(json.dumps({'passed':report['passed'],'runs':len(report['runs']),'failures':report['failures'],'seconds':report['seconds']}),flush=True)
