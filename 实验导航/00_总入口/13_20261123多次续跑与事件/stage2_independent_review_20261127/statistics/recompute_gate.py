"""Independent frozen Stage-2 gate calculations on a compact, raw-derived grid."""
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
NAMES = ['success', 'E_contact', 'E_lift', 'E_hold', 'E_drop']
BOOTSTRAPS = 2000
SEED = 195


def division(numerator, denominator):
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where(denominator != 0, numerator / denominator, np.nan)


def interval(draws, alpha=.05):
    finite = draws[np.isfinite(draws)]
    return None if not finite.size else np.quantile(finite, [alpha/2, 1-alpha/2]).tolist()


def cluster_weights(groups):
    keys, mapping = np.unique(groups, return_inverse=True)
    count = len(keys)
    drawn = np.random.default_rng(SEED).integers(count, size=(BOOTSTRAPS, count))
    multiplicity = np.eye(count, dtype=int)[drawn].sum(axis=1)[:, mapping]
    return multiplicity / multiplicity.sum(axis=1, keepdims=True)


def integer_anova(values):
    """Return unbiased pre-truncation components and the exact sign of MS_c-MS_r."""
    values = np.asarray(values, dtype=np.int64)
    _, candidates, repeats, _ = values.shape
    row = values.sum(2); col = values.sum(1); total = row.sum(1)
    row_square = (row**2).sum(1); col_square = (col**2).sum(1)
    between = candidates * row_square - total**2
    residual = (candidates*repeats*(values**2).sum((1, 2)) - candidates*row_square
                - repeats*col_square + total**2)
    if np.any(residual < 0) or np.any(between < 0):
        raise ValueError('invalid sums of squares')
    signed = (repeats-1)*between - residual
    scale = candidates*repeats*(candidates-1)*(repeats-1)
    return signed / (scale*repeats), residual / scale, signed


def approximated_effective(values):
    """IEEE-754 signs of the published order of operations; comparison only."""
    count_states, candidates, repeats, labels = values.shape
    signs = np.zeros((count_states, labels), dtype=bool)
    numeric = np.zeros_like(signs, dtype=float)
    for state in range(count_states):
        for label in range(labels):
            matrix = np.ascontiguousarray(values[state, :, :, label], dtype=float)
            grand = matrix.mean(); row = matrix.mean(axis=1); column = matrix.mean(axis=0)
            centered = matrix - grand - (row[:, None]-grand) - (column[None, :]-grand)
            between = repeats*((row-grand)**2).sum()/(candidates-1)
            residual = (centered**2).sum()/((candidates-1)*(repeats-1))
            numeric[state, label] = between-residual
            signs[state, label] = between > residual
    return signs, numeric


def headroom(values):
    maximum = values.max(1); random = values.mean(1)
    scores = values.sum(axis=2, keepdims=True) - values
    tied = scores == scores.max(axis=1, keepdims=True)
    realized = (tied*values).sum(1) / tied.sum(1)
    return np.stack([(maximum-random).mean(1), values.mean(2).max(1)-random.mean(1), (realized-random).mean(1)], axis=1)


def redrawn(candidate, residual, weights):
    cand = np.maximum(0, weights @ candidate); noise = weights @ residual
    return division(noise, cand+noise)


def gate(values, metadata, evidence=False):
    count_states, _, repeats, _ = values.shape
    groups = np.array([row['source_group'] for row in metadata]); weights = cluster_weights(groups)
    means = np.ones((1,count_states))/count_states
    hc = headroom(values[:,:,:,0]); head_point = (means @ hc)[0]; head_boot = weights @ hc
    candidate, residual, signs = integer_anova(values[:,:,:,:5]); float_signs, float_values = approximated_effective(values[:,:,:,:5]); table={}; eligibility={}; draws={}
    for label, name in enumerate(NAMES):
        start = {'E_contact':5, 'E_lift':6}.get(name)
        keep = np.ones(count_states, dtype=bool) if start is None else values[:,0,0,start] == 0
        if start is not None and np.any(values[:,:,:,start]!=values[:,0:1,0:1,start]):
            raise ValueError('candidate/repeat dependent initial conditions')
        if not keep.any():
            continue
        num = keep.sum(); cw = cluster_weights(groups[keep]); average = np.full((1,num),1/num)
        target_c = candidate[keep,label]; target_r = residual[keep,label]
        success_c = candidate[keep,0]; success_r = residual[keep,0]
        point = redrawn(target_c,target_r,average)[0]; success = redrawn(success_c,success_r,average)[0]
        total_var = np.maximum(success_c,0)+success_r
        rho_s = division(success_r,total_var); rho_e = division(target_r,np.maximum(target_c,0)+target_r)
        within = np.isfinite(rho_s) & np.isfinite(rho_e) & (total_var>0)
        within_delta = np.average((rho_s-rho_e)[within], weights=total_var[within]) if within.any() else None
        base = (values[keep,:,:,label]>0).mean()
        joint = ((values[keep,:,:,2]>0)&(values[keep,:,:,4]>0)).mean() if label==4 else None
        exact_effective = int((signs[keep,label]>0).sum()); fp_effective=int(float_signs[keep,label].sum())
        valid_rate = base>=.02 if name=='E_hold' else .02 <= (base if joint is None else joint) <= .98
        participating = np.flatnonzero(keep)[signs[keep,label]>0]
        entry={'states':int(num), 'sources':int(len(set(groups[keep]))),'effective_exact':exact_effective,
               'effective_float_replay':fp_effective, 'base':float(base), 'joint':None if joint is None else float(joint),
               'rho':float(point), 'icc':float(division(max(0,target_c.mean()),max(0,target_c.mean())+target_r.mean()/repeats)),
               'rho_success_on_same_subset':float(success),'delta':float(success-point), 'within':within_delta,
               'within_count':int(within.sum()), 'within_sources':int(len(set(groups[keep][within]))),
               'exact_effective_sources':int(len(set(groups[participating]))),
               'eligible':bool(num>=10 and exact_effective>=10 and valid_rate)}
        if evidence:
            wrong = (float_signs[:,label]!=(signs[:,label]>0)) & keep
            entry['float_misclassified'] = [{'state':metadata[idx]['state_id'], 'MS_c_minus_MS_r_float':float(float_values[idx,label]),
                        'exact_integer_numerator':int(signs[idx,label])} for idx in np.flatnonzero(wrong)]
        if label:
            series=redrawn(success_c,success_r,cw)-redrawn(target_c,target_r,cw)
            finite=series[np.isfinite(series)]
            entry['p_le_zero']=max(1/(BOOTSTRAPS+1), float(np.mean(finite<=0))) if len(finite) else None
            entry['n_valid_boot']=len(finite); entry['unadjusted_95']=interval(series)
            draws[name]=series; eligibility[name]=(num>=10 and valid_rate and fp_effective>=10)
        table[name]=entry

    def apply_holm(family):
        ordered=sorted(family, key=lambda name:table[name]['p_le_zero']); proceed=True; rows={}
        for index,name in enumerate(ordered):
            alpha=.05/(len(ordered)-index); bounds=interval(draws[name],alpha); event=table[name]
            own=bool(bounds and bounds[0]>0 and event['delta']>=.10 and event['within'] is not None and event['within']>0)
            status=('pass' if own else 'fail') if proceed else 'blocked_by_previous'
            rows[name]={'alpha':alpha, 'ci':bounds, 'own':own, 'status':status}
            proceed=proceed and own
        return {'order':ordered,'tests':rows,'passes':[name for name,row in rows.items() if row['status']=='pass']}
    corrected=apply_holm([name for name in NAMES[1:] if table[name]['eligible']]); floating=apply_holm([name for name in NAMES[1:] if eligibility[name]])
    g1_ci=interval(head_boot[:,2]); ratio=division(head_point[2],head_point[0])
    return {'states':count_states,'sources':len(set(groups)), 'columns':repeats,
            'headroom':dict(zip(['O1','Oin','OL'],head_point.tolist()))|{'RL':float(ratio), 'OL_ci':g1_ci, 'G1':bool(head_point[2]>=.05 and g1_ci[0]>0)},
            'events':table, 'exact_holm':corrected, 'float_replay_holm':floating}


def one_summary(graph):
    contact=graph['events']['E_contact']; corrected=graph['exact_holm']; test=corrected['tests'].get('E_contact')
    return {'states':graph['states'], 'sources':graph['sources'],'contact_effective':contact['effective_exact'], 'contact_delta':contact['delta'],
            'contact_within':contact['within'], 'contact_within_n':contact['within_count'], 'contact_holm':test,'G1':graph['headroom']['G1'],
            'G2_events':corrected['passes']}


def compare_sets(native, offset, metadata):
    groups=np.array([row['source_group'] for row in metadata]); weights=cluster_weights(groups)
    hn=headroom(native[:,:,:,0]); ho=headroom(offset[:,:,:,0]); nboot=weights@hn; oboot=weights@ho
    result={'RL':{'native':float(hn[:,2].sum()/hn[:,0].sum()), 'offset':float(ho[:,2].sum()/ho[:,0].sum()),
                  'ci':interval(division(oboot[:,2],oboot[:,0])-division(nboot[:,2],nboot[:,0]))}}
    for idx,name in enumerate(NAMES):
        nc,nr,_=integer_anova(native[:,:,:,:5]); oc,orr,_=integer_anova(offset[:,:,:,:5]); ave=np.ones((1,len(metadata)))/len(metadata)
        ds=redrawn(oc[:,idx],orr[:,idx],weights)-redrawn(nc[:,idx],nr[:,idx],weights)
        result['rho_'+name]={'native':float(redrawn(nc[:,idx],nr[:,idx],ave)[0]),'offset':float(redrawn(oc[:,idx],orr[:,idx],ave)[0]),
                             'valid':int(np.isfinite(ds).sum()),'ci':interval(ds)}
    return result


def screen(values):
    view=values[:,:,0,:5]; rates=(view>0).mean((0,1)); counts=(np.ptp(view,axis=1)>0).sum(0)
    return {'n_different':dict(zip(NAMES,counts.tolist())),'nonzero':dict(zip(NAMES,(view>0).sum((0,1)).tolist())),
            'S1':bool(counts[0]<5),'S2':bool(np.all(counts[1:]<10) or np.all((rates[1:]<.02)|(rates[1:]>.98)))}


def semantic(raw, labels):
    source = raw[:,:,:,4]; ordered = raw[:,:,:,labels.index('ordered_drop')]; strict=raw[:,:,:,labels.index('zero_fingers_ordered_drop')]
    return {'cells':source.size,'frozen':int(source.sum()),'downward_rather_than_range':int(ordered.sum()),
            'downward_and_neither_finger_in_contact':int(strict.sum()), 'range_only_positive':int(((source>0)&(ordered==0)).sum())}


def check_known_answers():
    sample=np.zeros((1,7,8,1),dtype=int); sample[0,0,0,0]=1
    cand, noise, signs=integer_anova(sample)
    assert signs[0,0]==0 and cand[0,0]==0 and noise[0,0]>0
    sample[:]=0; sample[:,1,:,0]=1; cand,noise,signs=integer_anova(sample)
    assert signs[0,0]>0 and noise[0,0]==0 and np.allclose(headroom(sample[:,:,:,0]),6/7)
    assert np.allclose(cluster_weights(['a','b','a']).sum(1),1)


def serialize(value):
    if isinstance(value,dict): return {key:serialize(row) for key,row in value.items()}
    if isinstance(value,(list,tuple)): return [serialize(row) for row in value]
    if isinstance(value,np.generic): value=value.item()
    if isinstance(value,float) and not np.isfinite(value): return None
    return value


def main():
    check_known_answers(); path=HERE/'raw_metrics.json.gz'; raw=gzip.decompress(path.read_bytes()); payload=json.loads(raw)
    metadata=payload['meta']; labels=payload['labels']; native=np.asarray(payload['native']); offset=np.concatenate([native[:,:1],np.asarray(payload['offset'])],axis=1)
    sub=np.array([row['layer']=='M' for row in metadata]); rows=[row for idx,row in enumerate(metadata) if sub[idx]]
    assert len(rows)==30 and offset.shape[:3]==(70,7,8) and native.shape[:3]==(70,4,8)
    ms=offset[sub]; ns=native[sub]
    result={'source_uncompressed_sha256':hashlib.sha256(raw).hexdigest(),'input_files':{'stage1':2240,'stage2':3360},
            'M':gate(ms, rows, True), 'native_M':gate(ns, rows, True), 'M_paired':compare_sets(ns,ms,rows), 'M_screen_r1':screen(ms),
            'M_drop_semantics':semantic(ms,labels), 'all_drop_semantics':semantic(offset,labels)}
    by_layer={}; weighted=np.zeros(3)
    for layer,size in [('M',30),('F',31),('S',501)]:
        mask=[row['layer']==layer for row in metadata]; points=headroom(offset[mask,:,:,0]).mean(0); weighted+=size/562*points
        by_layer[layer]={'states':int(sum(mask)), 'O1_Oin_OL':points.tolist(),'RL':float(division(points[2],points[0]))}
    result['stratified_headroom']={'strata':by_layer, 'O1_Oin_OL':weighted.tolist(),'RL':float(weighted[2]/weighted[0])}
    result['nonconfirmatory_sensitivity']={}
    for rep in range(8):
        result['nonconfirmatory_sensitivity'][f'omit_r{rep+1}']=one_summary(gate(np.delete(ms,rep,2),rows))
    for source in sorted({row['source_group'] for row in rows}):
        kept=[idx for idx,row in enumerate(rows) if row['source_group']!=source]
        result['nonconfirmatory_sensitivity']['omit_'+source]=one_summary(gate(ms[kept],[rows[idx] for idx in kept]))
    for alternative in ('ordered_drop','zero_fingers_ordered_drop'):
        variant=ms.copy(); variant[:,:,:,4]=variant[:,:,:,labels.index(alternative)]
        audit=gate(variant,rows); result['nonconfirmatory_sensitivity'][alternative]=one_summary(audit)|{'drop':audit['events']['E_drop']}
    result=serialize(result); (HERE/'independent_gate.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf8')
    print(json.dumps({'M':one_summary(result['M']), 'M_head':result['M']['headroom'], 'paired_RL':result['M_paired']['RL'],
                      'exact_holm':result['M']['exact_holm'], 'drop_semantics':result['M_drop_semantics'],
                      'omit_r1':result['nonconfirmatory_sensitivity']['omit_r1']},indent=2))


if __name__=='__main__':
    main()
