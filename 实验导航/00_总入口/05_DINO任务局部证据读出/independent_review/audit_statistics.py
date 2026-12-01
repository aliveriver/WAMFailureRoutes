"""Independent numpy score and cluster-CI audit; no study metric functions."""
import hashlib
import json
from pathlib import Path
import time

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OLD = ROOT.parent / "frozen_consequence_20261109"
OUT = Path(__file__).resolve().parent
started = time.monotonic()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


C = {r["candidate_id"]: r for r in map(json.loads, (OLD/"candidates.jsonl").read_text().splitlines())}
P = {r["pair_id"]: r for r in map(json.loads, (OLD/"pairs.jsonl").read_text().splitlines())}
E = read(ROOT/"evaluation.json")
score_manifest = read(ROOT/"scores_complete.json")["entries"]
full_pairs = [P[x] for x in np.load(ROOT/"scores/dino_dual_195_best.npz")["pair_ids"]]
groups = sorted({p["association_group"] for p in full_pairs})
g_index = {g:i for i,g in enumerate(groups)}
bootstrap = np.random.default_rng(195).multinomial(len(groups), np.ones(len(groups))/len(groups), 2000)
points_checked, null_checked, max_point_error = 0, 0, 0.
saved_points, saved_draws, errors = {}, {}, []
numerics = {}


def subset(key, ids, pairs):
    if key == "full":
        return ids, pairs
    if key == "fixed_near":
        ps = [p for p in pairs if p["near"]]
        selected = {p[k] for p in ps for k in ("candidate1", "candidate2")}
        return [c for c in ids if c in selected], ps
    if key in ("clipped", "unclipped"):
        clip = key == "clipped"
        return ([c for c in ids if (C[c]["clip_max"] > 0) == clip],
                [p for p in pairs if any(C[p[k]]["clip_max"] > 0 for k in ("candidate1", "candidate2")) == clip])
    assert key.startswith("task/")
    task = key[5:]
    return [c for c in ids if C[c]["task"] == task], [p for p in pairs if p["task"] == task]


def auc_batch(y, scores, weight):
    order = np.argsort(scores, kind="stable")
    y, scores, weight = y[order], scores[order], weight[:, order]
    _, starts = np.unique(scores, return_index=True)
    pos = np.add.reduceat(weight*y, starts, axis=1)
    neg = np.add.reduceat(weight*(1-y), starts, axis=1)
    den = pos.sum(1)*neg.sum(1)
    num = (pos*(np.cumsum(neg,axis=1)-.5*neg)).sum(1)
    return np.divide(num, den, out=np.full_like(num,np.nan), where=den != 0)


def measure(ids, pairs, logits, scores, pref):
    y = np.array([C[c]["success"] for c in ids], dtype=float)
    s = np.array([scores[c] for c in ids])
    point = {}
    point["AUROC"] = float(auc_batch(y,s,np.ones((1,len(ids))))[0])
    pos, neg = y == 1, y == 0
    point["success_mean"] = float(s[pos].mean()) if pos.any() else None
    point["failure_mean"] = float(s[neg].mean()) if neg.any() else None
    point["failure_mean_as_optimism"] = point["failure_mean"]
    point["success_minus_failure_gap"] = point["success_mean"]-point["failure_mean"] if pos.any() and neg.any() else None
    point["failure_score_at_least_half"] = float((s[neg]>=.5).mean()) if neg.any() else None
    point["success_score_below_half"] = float((s[pos]<.5).mean()) if pos.any() else None
    if not np.isfinite(point["AUROC"]):
        point["AUROC"] = None
    y1 = np.array([C[p["candidate1"]]["success"] for p in pairs], dtype=float)
    y2 = np.array([C[p["candidate2"]]["success"] for p in pairs], dtype=float)
    d = np.array([pref[p["pair_id"]] for p in pairs])
    diff = np.array([logits[p["candidate1"]]-logits[p["candidate2"]] for p in pairs])
    mixed = y1 != y2
    correct = np.where(d == 0,.5,(d*(y1-y2)>0).astype(float))
    independent = np.where(diff == 0,.5,(diff*(y1-y2)>0).astype(float))
    point["mixed_accuracy"] = float(correct[mixed].mean()) if mixed.any() else None
    point["independent_value_mixed_accuracy"] = float(independent[mixed].mean()) if mixed.any() else None
    point["selected_success_mixed"] = point["mixed_accuracy"]
    point["selected_success_all"] = float(np.where(d>0,y1,np.where(d<0,y2,(y1+y2)/2)).mean())
    point["success_success_coverage"] = float(((y1==1)&(y2==1)).mean())
    point["failure_failure_coverage"] = float(((y1==0)&(y2==0)).mean())
    point["mixed_tie_fraction"] = float((d[mixed]==0).mean()) if mixed.any() else None
    cg = np.array([g_index[C[c]["association_group"]] for c in ids])
    draws = {"AUROC": auc_batch(y, s, bootstrap[:, cg].astype(float))}
    pg = np.array([g_index[p["association_group"]] for p in pairs])
    denominator = bootstrap @ np.bincount(pg[mixed], minlength=len(groups))
    for key, values in (("mixed_accuracy", correct), ("independent_value_mixed_accuracy", independent)):
        numerator = bootstrap @ np.bincount(pg[mixed], weights=values[mixed], minlength=len(groups))
        draws[key] = np.divide(numerator,denominator,out=np.full_like(numerator,np.nan,dtype=float),where=denominator!=0)
    return point, draws


for entry, strata in E["entries"].items():
    name, seed, pick = entry.split("/")
    file = ROOT/"scores"/f"{name}_{seed}_{pick}.npz"
    assert hashlib.sha256(file.read_bytes()).hexdigest() == score_manifest[entry]["scores_sha256"]
    with np.load(file) as z:
        ids, pairs = z["candidate_ids"].tolist(), [P[x] for x in z["pair_ids"]]
        assert all(C[c]["split"] == "eval" for c in ids)
        logits, scores, pref = dict(zip(ids,z["logits"].astype(float))), dict(zip(ids,z["scores"].astype(float))), dict(zip(z["pair_ids"],z["preference"].astype(float)))
        y = np.array([C[c]["success"] for c in ids],float)
        p_auc = auc_batch(y,z["scores"],np.ones((1,len(ids))))[0]
        l_auc = auc_batch(y,z["logits"],np.ones((1,len(ids))))[0]
        numerics[entry] = {"probability_vs_logit_AUROC_difference": float(p_auc-l_auc),
                           "saturated_probabilities":int(((z["scores"]==0)|(z["scores"]==1)).sum())}
    for key, reported in strata.items():
        cs,ps = subset(key,ids,pairs)
        assert len(cs)==reported["unique_candidates"] and len(ps)==reported["pairs"]
        actual, draws = measure(cs,ps,logits,scores,pref)
        for metric,value in actual.items():
            ref = reported["metrics"][metric]["value"]
            if value is None or ref is None:
                assert value is ref
                null_checked += 1
                continue
            error = abs(value-ref)
            max_point_error = max(max_point_error,error)
            points_checked += 1
            if error>1e-12:
                errors.append([entry,key,metric,value,ref])
        saved_points[(pick,name,seed,key)] = actual
        saved_draws[(pick,name,seed,key)] = draws
    print(json.dumps({"score_file":entry,"points_checked":points_checked}),flush=True)

comparisons={}
max_ci_error=0.
ci_checked=0
for key, metrics in E["differences"].items():
    pick, comparison, subset_name = key.split("/",2)
    left,right = comparison.split("_minus_")
    comparisons[key]={}
    for metric, reported in metrics.items():
        a = np.mean([saved_points[(pick,left,str(s),subset_name)][metric] for s in (195,196,197)])
        b = np.mean([saved_points[(pick,right,str(s),subset_name)][metric] for s in (195,196,197)])
        assert abs((a-b)-reported["mean"]) < 1e-12
        differences = np.mean([saved_draws[(pick,left,str(s),subset_name)][metric] -
                               saved_draws[(pick,right,str(s),subset_name)][metric] for s in (195,196,197)],axis=0)
        valid=differences[np.isfinite(differences)]
        low,high=np.quantile(valid,[.025,.975])
        ci=reported["cluster_CI95"]
        error=max(abs(low-ci["low"]),abs(high-ci["high"]))
        assert len(valid)==ci["valid_replicates"]
        max_ci_error=max(max_ci_error,error);ci_checked+=1
        if error>1e-12:
            errors.append([key,metric,"CI",float(low),float(high),ci])
        comparisons[key][metric]={"mean":float(a-b),"low":float(low),"high":float(high)}
report={"passed":not errors,"score_files":len(E["entries"]),"numeric_points":points_checked,
        "null_points":null_checked,"max_point_error":max_point_error,"paired_CIs":ci_checked,
        "max_CI_error":max_ci_error,"errors":errors,"comparisons":comparisons,
        "probability_numerics":numerics,"seconds":time.monotonic()-started,
        "study_metric_functions_imported":False,"test_opened":False}
(OUT/"statistics.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
print(json.dumps({k:v for k,v in report.items() if k not in ("comparisons","probability_numerics")}),flush=True)
