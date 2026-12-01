import hashlib, json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent.parent
OUT=Path(__file__).resolve().parent
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def read(name): return json.loads((ROOT/name).read_text(encoding='utf-8'))
def lines(name): return [json.loads(x) for x in (ROOT/name).read_text(encoding='utf-8').splitlines()]
C={x['candidate_id']:x for x in lines('candidates.jsonl')}
P={x['pair_id']:x for x in lines('pairs.jsonl')}
E=read('evaluation.json')
A=read('completion_audit.json')
errors=[]; count=0; max_error=0.; saved={}
def auc(y,s,w=None):
    if w is None: w=np.ones(len(y))
    order=np.argsort(s,kind='stable'); y=y[order]; s=s[order]; w=w[order]
    _,start=np.unique(s,return_index=True)
    pos=np.add.reduceat(w*y,start); neg=np.add.reduceat(w*(1-y),start)
    den=pos.sum()*neg.sum()
    return float((pos*(np.cumsum(neg)-.5*neg)).sum()/den) if den else None
def subset(key,cs,ps):
    if key=='full':return cs,ps
    if key=='fixed_near':
        p=[p for p in ps if p['near']]; ids={p[k] for p in p for k in ('candidate1','candidate2')}
        return [c for c in cs if c in ids],p
    if key.startswith('task/'):
        task=key[5:];return [c for c in cs if C[c]['task']==task],[p for p in ps if p['task']==task]
    if key in ('clipped','unclipped'):
        clip=key=='clipped'
        return [c for c in cs if (C[c]['clip_max']>0)==clip],[p for p in ps if any(C[p[k]]['clip_max']>0 for k in ('candidate1','candidate2'))==clip]
    if key=='same_family_same_severity':
        p=[p for p in ps if len(p['families1'])==len(p['families2'])==len(p['severities1'])==len(p['severities2'])==1 and p['families1']==p['families2'] and p['severities1']==p['severities2']]
        ids={p[k] for p in p for k in ('candidate1','candidate2')}
        return [c for c in cs if c in ids],p
    stem,val=key.split('/',1)
    field='family' if stem=='singleton_family' else 'severity'
    val=val if field=='family' else float(val)
    fam='families' if field=='family' else 'severities'
    return [c for c in cs if {o[field] for o in C[c]['occurrences']}=={val}], [p for p in ps if len(p[fam+'1'])==len(p[fam+'2'])==1 and (p[fam+'1']==[val] or p[fam+'2']==[val])]
def calc(cs,ps,l,s,d):
    out={}
    if cs:
        y=np.array([C[c]['success'] for c in cs],bool); sc=np.array([s[c] for c in cs])
        sm=float(sc[y].mean()) if y.any() else None; fm=float(sc[~y].mean()) if (~y).any() else None
        out.update(AUROC=auc(y,sc),success_mean=sm,failure_mean=fm,success_minus_failure_gap=sm-fm if sm is not None and fm is not None else None,failure_mean_as_optimism=fm,
                   failure_score_at_least_half=float((sc[~y]>=.5).mean()) if (~y).any() else None,success_score_below_half=float((sc[y]<.5).mean()) if y.any() else None)
    if ps:
        y1=np.array([C[p['candidate1']]['success'] for p in ps],int);y2=np.array([C[p['candidate2']]['success'] for p in ps],int)
        pref=np.array([d[p['pair_id']] for p in ps]); di=np.array([l[p['candidate1']]-l[p['candidate2']] for p in ps]); mix=y1!=y2
        correctness=lambda v: np.where(v==0,.5,(v*(y1-y2)>0).astype(float))
        acc=float(correctness(pref)[mix].mean()) if mix.any() else None
        out.update(mixed_accuracy=acc,independent_value_mixed_accuracy=float(correctness(di)[mix].mean()) if mix.any() else None,selected_success_mixed=acc,
            selected_success_all=float(np.where(pref>0,y1,np.where(pref<0,y2,(y1+y2)/2)).mean()),success_success_coverage=float(((y1==1)&(y2==1)).mean()),failure_failure_coverage=float(((y1==0)&(y2==0)).mean()),mixed_tie_fraction=float((pref[mix]==0).mean()) if mix.any() else None)
    return out
hash_checks=0
for pool, models in E['pools'].items():
    for label,entry in models.items():
        name,seed=label.rsplit('/',1) if '/' in label else (label,'None')
        file=ROOT/'evaluation_predictions'/f'{pool}_{name}_{seed}.npz'
        assert sha(file)==A['prediction_files_sha256'][file.name];hash_checks+=1
        with np.load(file) as z: z={k:z[k].copy() for k in z.files}
        cs=z['candidate_ids'].tolist();ps=[P[p] for p in z['pair_ids'].tolist()]
        assert all(C[c]['split']=='eval' for c in cs)
        l=dict(zip(cs,z['logits'].astype(float)));s=dict(zip(cs,z['scores'].astype(float)));d=dict(zip(z['pair_ids'],z['preference'].astype(float)))
        saved[(pool,name,seed)]=(cs,ps,l,s,d)
        for key, reported in entry['strata'].items():
            sc,sp=subset(key,cs,ps); actual=calc(sc,sp,l,s,d)
            assert len(sc)==reported['unique_candidates'] and len(sp)==reported['pairs']
            for metric,val in actual.items():
                ref=reported['metrics'][metric]['value'];count+=1
                err=abs(val-ref) if val is not None and ref is not None else (0 if val is ref else float('inf'))
                max_error=max(max_error,err)
                if err>1e-12:errors.append([pool,label,key,metric,val,ref])
print(json.dumps({'stage':'point_metrics','predictions':hash_checks,'points':count,'max_error':max_error,'errors':len(errors)}),flush=True)
CI={}
single='current_single_future_transformer';dual='current_dual_future_transformer';match='current_matched_dual_future_difference'
for pool in E['pools']:
    base=saved[(pool,single,'195')];groups=sorted({p['association_group'] for p in base[1]});lookup={g:i for i,g in enumerate(groups)}
    draws=np.random.default_rng(195).multinomial(len(groups),np.ones(len(groups))/len(groups),size=2000)
    for key in ['full','fixed_near']:
        distributions={}
        for name in [single,dual,match]:
            each=[]
            for seed in ['195','196','197']:
                cs,ps,l,s,d=saved[(pool,name,seed)];cs,ps=subset(key,cs,ps)
                ps=[p for p in ps if C[p['candidate1']]['success']!=C[p['candidate2']]['success']]
                g=np.array([lookup[p['association_group']] for p in ps]);
                correct=np.array([.5 if d[p['pair_id']]==0 else float(d[p['pair_id']]*(int(C[p['candidate1']]['success'])-int(C[p['candidate2']]['success']))>0) for p in ps])
                numer=np.bincount(g,weights=correct,minlength=len(groups));denom=np.bincount(g,minlength=len(groups))
                each.append((draws@numer)/(draws@denom))
            distributions[name]=np.mean(each,axis=0)
        for left,right in [(dual,single),(match,dual)]:
            k=f'{pool}/{key}/{left}_minus_{right}';q=np.quantile(distributions[left]-distributions[right],[.025,.975]);ref=E['differences'][k]['mixed_accuracy']['paired_cluster_CI95']
            err=max(abs(q[0]-ref['low']),abs(q[1]-ref['high']));assert err<1e-12
            CI[k]={'low':float(q[0]),'high':float(q[1]),'max_error':float(err)}
summary={'point_metrics_recomputed':count,'prediction_files_hash_verified':hash_checks,'max_point_error':max_error,'errors':errors,'paired_CIs_recomputed':CI}
for pool in E['pools']:
    summary[pool]={}
    for subset_name in ['full','fixed_near','unclipped','clipped']:
        summary[pool][subset_name]={}
        for name in [single,dual,match,'current_dual_action_transformer']:
            vals=[]
            for seed in ['195','196','197']:
                cs,ps,l,s,d=saved[(pool,name,seed)];cs,ps=subset(subset_name,cs,ps);vals.append(calc(cs,ps,l,s,d)['mixed_accuracy'])
            summary[pool][subset_name][name]=float(np.mean(vals))
summary['passed']=not errors
(OUT/'local_metrics.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
print(json.dumps(summary),flush=True)
