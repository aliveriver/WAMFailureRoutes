"""Fixed ridge readouts trained only on development training sources."""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from .core import EVENTS, file_sha256, load_jsonl, record_to_preexecution, sha256, validate_grid
from .historical import need, save
from .models import Prediction
from .protocol import load_protocol
from .split import load_split
from .statistics import binary_variance_target

BASE = 'action_proprio_ridge'
CURRENT = 'current_rgb_ridge'
WAM = 'cosmos_future_ridge'


def visible(row):
    return sha256([row['model_input'], row['action']])


def load_features(path, adapter=WAM):
    doc = json.loads(Path(path).read_bytes())
    schema = 'imagined-minus-current-two-rgb-4x4-v1' if adapter==WAM else 'current-two-rgb-4x4-v1'
    need(doc['adapter'] == adapter and doc['schema'] == schema, 'wrong sensory feature cache')
    table = {}
    for item in doc['records']:
        key = (item['source_group'], item['state_id'], item['candidate_id'])
        need(key not in table and (adapter!=WAM or min(item['actual_dit_calls'],item['denoise_calls'])>0) and
             len(item['features']) == (192 if adapter==WAM else 96) and np.isfinite(item['features']).all(), 'invalid or duplicate feature row')
        table[key] = item
    return table


def features(pre, table):
    action = np.asarray(pre['action'], dtype=float).reshape(4, 4, 7).mean(axis=1).ravel()
    language = np.zeros(16)
    for word in pre['model_input']['language'].lower().split(): language[int(sha256(word)[:8],16)%16]+=1
    vector = np.r_[pre['model_input']['observation']['proprio'], action, language]
    if table is not None:
        item = table[(pre['source_group'], pre['state_id'], pre['candidate_id'])]
        need(item['visible_sha256'] == visible(pre), 'imagined feature input mismatch')
        need(item['input_sha256'] == pre['model_input']['observation'].get('sensor_file_sha256'), 'imagined feature sensor file mismatch')
        need(item['task_sha256'] == pre['model_input']['observation'].get('task_sha256'), 'language embedding does not match Cosmos input')
        vector = np.r_[vector, item['features']]
    return vector


def fit(run, adapter, features_path=None, output_dir=None):
    need(adapter in (BASE,CURRENT,WAM) and (adapter != BASE) == (features_path is not None), 'adapter/feature mismatch')
    protocol_hash = load_protocol(Path(__file__).with_name('protocol.json'))[1]
    pre_path = run/'preexecution.jsonl'; input_hash = file_sha256(pre_path)
    pre = load_jsonl(pre_path, pre_only=True)
    split = load_split(run/'split.json', pre, input_sha256=input_hash, protocol_sha256=protocol_hash)
    train = {group for group,val in split['assignments'].items() if val=='train'}
    labels_path = run/'training.jsonl'; outcomes = load_jsonl(labels_path, require_outcome=True)
    validate_grid(outcomes, set(range(4)), 3)
    truth = defaultdict(list); expected = {row.unit_key:row for row in pre if row.source_group in train}
    need(set(expected) == {row.unit_key for row in outcomes}, 'fit labels must cover exactly training sources; never score sources')
    for row in outcomes:
        need(record_to_preexecution(row) == record_to_preexecution(expected[row.unit_key]), 'fit action/observation mismatch')
        truth[row.candidate_key].append(row)
    table = load_features(features_path,adapter) if features_path else None
    if table is not None:
        need(set(table) == {row.candidate_key for row in pre}, 'incomplete candidate futures')
    design, targets, weights = [], [], []
    counts = {group:sum(key[0]==group for key in truth) for group in train}
    for key, repeats in sorted(truth.items()):
        design.append(features(record_to_preexecution(expected[repeats[0].unit_key]), table))
        success = [row.success for row in repeats]
        targets.append([np.mean([row.events[event] for row in repeats]) for event in EVENTS] +
                       [np.mean(success), binary_variance_target(success)])
        weights.append(1/counts[key[0]])
    matrix = np.asarray(design); labels = np.asarray(targets)
    weights = np.asarray(weights); weights /= weights.mean()
    means = np.average(matrix, axis=0, weights=weights)
    scale = np.sqrt(np.average((matrix-means)**2, axis=0, weights=weights)); scale[scale < 1e-8] = 1
    standardized = (matrix-means)/scale; intercept = np.average(labels, axis=0, weights=weights)
    gram = standardized.T @ (weights[:,None] * standardized)
    coefficients = np.linalg.solve(gram + np.eye(gram.shape[0])*10, standardized.T @ (weights[:,None]*(labels-intercept)))
    need(np.isfinite(coefficients).all(), 'fit failed')
    model = dict(adapter=adapter, targets=[*EVENTS,'p_success','variance'], means=means.tolist(), scale=scale.tolist(),
                 coefficients=coefficients.tolist(), intercept=intercept.tolist(), train_sources=sorted(train),
                 train_units=len(outcomes), train_candidates=len(design), train_sha256=file_sha256(labels_path),
                 split_sha256=split['manifest_sha256'], preexecution_sha256=input_hash, protocol_sha256=protocol_hash,
                 feature_file_sha256=file_sha256(features_path) if features_path else None, ridge=10)
    return save((output_dir or run)/(adapter+'.json'), model)


class RidgePredictor:
    def __init__(self, model, table, digest):
        self.name, self.version = model['adapter'], digest
        self.table = table
        self.means, self.scale, self.coef, self.bias = map(np.asarray, (model['means'],model['scale'],model['coefficients'],model['intercept']))

    def predict(self, pre):
        values = (features(pre, self.table)-self.means)/self.scale @ self.coef + self.bias
        need(np.isfinite(values).all(), 'nonfinite readout')
        contact,lift,hold,drop,success,variance = values
        probs = dict(E_contact=float(np.clip(contact,0,1)), E_lift=float(np.clip(lift,0,1)), E_hold=float(np.clip(hold,0,221)), E_drop=float(np.clip(drop,0,1)))
        variance = float(np.clip(variance,0,.25))
        return Prediction(pre['candidate_id'],pre['state_id'],pre['source_group'],pre['candidate_slot'],probs,
                          float(np.clip(success,0,1)),1-variance,variance,{},self.name,self.version)


def load_predictor(path, features_path, adapter, split, input_hash, protocol_hash):
    model = json.loads(Path(path).read_bytes()); train = sorted(key for key,value in split['assignments'].items() if value=='train')
    need(train and model['train_sources'] == train and model['adapter'] == adapter and model['split_sha256'] == split['manifest_sha256']
         and model['preexecution_sha256']==input_hash and model['protocol_sha256']==protocol_hash and
         (adapter != BASE) == bool(features_path) and model['feature_file_sha256']==(file_sha256(features_path) if features_path else None),
         'readout provenance mismatch')
    return RidgePredictor(model,load_features(features_path,adapter) if features_path else None,file_sha256(path))
