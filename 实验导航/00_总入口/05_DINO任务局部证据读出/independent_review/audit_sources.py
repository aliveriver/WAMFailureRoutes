"""Independently check exact real frames, unchanged source assets and sample schedules."""
from collections import defaultdict
from functools import lru_cache
import hashlib
import io
import json
from pathlib import Path
import time

import h5py
import numpy as np
from PIL import Image

ROOT = Path("/srv/wam/data/WAMFailureRoutes/task_local_evidence_20261109")
OLD = ROOT.parent/"frozen_consequence_20261109"
OUT = ROOT/"independent_review"
started = time.monotonic()


def read(path):
    return json.loads(path.read_text())


def lines(path):
    return [json.loads(s) for s in path.read_text().splitlines() if s.strip()]


def sha(path):
    h = hashlib.sha256()
    with open(path,"rb") as f:
        for b in iter(lambda:f.read(4*1024*1024),b""):
            h.update(b)
    return h.hexdigest()


inputs = read(ROOT/"inputs.json")
for name,digest in inputs["manifests"].items():
    assert sha(OLD/name)==digest
C={c["candidate_id"]:c for c in lines(OLD/"candidates.jsonl")}
I=read(OLD/"cache_index.json")
alignment=read(ROOT/"real_alignment.json")
rows={r["candidate_id"]:r for r in alignment["rows"]}
assert set(rows)==set(I["candidate_ids"])
migration={r["target"]:r["sha256"] for r in lines(OLD/"migration_verified.jsonl") if "sha256" in r}
checked={}
opened=set()


@lru_cache(maxsize=128)
def episode(path):
    if path not in checked:
        assert sha(path)==migration[path], path
        checked[path]=migration[path]
    with h5py.File(path,"r") as h:
        meta=json.loads(h.attrs["metadata"])
        assert meta.get("split")!="test"
        arrays={k:h[k][:] for k in ("actions","sim_states","success_steps")}
        assert h.attrs["alignment"]=="observation[t] precedes actions[t]; terminal observation stored separately"
        assert bool(arrays["success_steps"].any())==bool(h.attrs["success"])
    opened.add(path)
    return meta,arrays


def frame(path,t):
    with h5py.File(path,"r") as h:
        length=len(h["actions"])
        assert 0<=t<=length
        images=[]
        for k in ("primary_images_jpeg","wrist_images_jpeg"):
            raw=h["terminal_"+k][:] if t==length else h[k][t]
            image=np.asarray(Image.open(io.BytesIO(np.asarray(raw,np.uint8).tobytes())).convert("RGB"))
            assert image.shape==(224,224,3)
            images.append(image.transpose(2,0,1))
        return np.stack(images)


occurrences,terminals=0,0
for number,cid in enumerate(I["candidate_ids"],1):
    c=C[cid];record=rows[cid]
    assert c["split"] in ("train","eval")
    t=c["t"];end=t+16
    assert end==c["future_t"]==record["future_t"]
    assert record["path"]==c["path"] and record["t"]==t
    meta,a=episode(c["path"])
    assert end<=len(a["actions"])
    assert bool(a["success_steps"].any())==c["success"]
    rgb=frame(c["path"],end)
    assert hashlib.sha256(rgb.tobytes()).hexdigest()==record["rgb_sha256"]
    terminal=end==len(a["actions"])
    assert terminal==record["terminal"]
    terminals+=terminal
    for occurrence in c["occurrences"]:
        _,other=episode(occurrence["path"])
        assert np.array_equal(a["actions"][t:end],other["actions"][t:end])
        assert np.array_equal(a["sim_states"][end],other["sim_states"][end])
        assert bool(other["success_steps"].any())==occurrence["success"]==c["success"]
        if occurrence["path"]!=c["path"]:
            assert np.array_equal(rgb,frame(occurrence["path"],end))
        occurrences+=1
    if number%500==0:
        print(json.dumps({"verified_real_frames":number,"files_hashed":len(checked)}),flush=True)
assert terminals==alignment["terminals"] and not alignment["missing"]

excluded=set(read(OLD/"model_input_precision.json")["excluded_pair_ids"])
pairs=sorted([p for p in lines(OLD/"pairs.jsonl") if p["pair_id"] not in excluded],key=lambda p:p["pair_id"])
is_val=lambda group:int(hashlib.sha256(group.encode()).hexdigest(),16)%5==0
fit=[p for p in pairs if p["split"]=="train" and not is_val(p["association_group"])]
nested=defaultdict(lambda:defaultdict(list))
for row,p in enumerate(fit):
    nested[p["association_group"]][p["state_id"]].append(row)
groups=sorted(nested)
states={g:sorted(nested[g]) for g in groups}
schedules={}
for seed in (195,196,197):
    rng=np.random.RandomState(seed)
    actual_pairs=np.empty((8000,16),np.int32)
    actual_swaps=np.empty((8000,16),bool)
    for step in range(8000):
        for b in range(16):
            g=groups[rng.randint(len(groups))]
            s=states[g][rng.randint(len(states[g]))]
            options=nested[g][s]
            actual_pairs[step,b]=options[rng.randint(len(options))]
        actual_swaps[step]=rng.rand(16)<.5
    with np.load(ROOT/f"schedule_{seed}.npz") as z:
        assert np.array_equal(z["pairs"],actual_pairs)
        assert np.array_equal(z["swaps"],actual_swaps)
    schedules[str(seed)]={"matches_independent_sampler":True,"swap_fraction":float(actual_swaps.mean()),
                          "sha256":sha(ROOT/f"schedule_{seed}.npz")}
report={"passed":True,"project_functions_imported":False,"test_opened":False,
        "candidate_frames":len(rows),"occurrences":occurrences,"terminal_frames":terminals,
        "source_HDF5_hashes":len(checked),"raw_real_RGB_hashes_match":True,
        "same_candidate_other_occurrence_endpoints_and_RGB_match":True,
        "executed_success_labels_match":True,"old_manifests_unchanged":True,
        "fit_groups":len(groups),"fit_pairs":len(fit),"schedules":schedules,
        "seconds":time.monotonic()-started}
(OUT/"sources.json").write_text(json.dumps(report,indent=2))
print(json.dumps(report),flush=True)
