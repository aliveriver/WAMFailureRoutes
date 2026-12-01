"""Deterministic source-disjoint development split. No self-attested confirmation."""
import json
from collections import defaultdict
from pathlib import Path

from .core import ContractError, output_path_guard, sha256, validate_grid


def make_split(records, *, seed=195, fractions=None, confirmation_config=None, input_sha256,
               protocol_sha256=None, minimum_sources=20):
    if confirmation_config is not None:
        raise ContractError('Independent confirmation needs a verified, separately preregistered new cohort; not enabled here')
    if type(seed) is not int or seed != 195 or fractions not in (None, {'train':.8,'test':.2}):
        raise ContractError('allocation differs from preregistered development split')
    for digest in [input_sha256] + ([protocol_sha256] if protocol_sha256 is not None else []):
        if len(digest)!=64 or set(digest)-set('0123456789abcdef'):
            raise ContractError('invalid split digest')
    records=list(records); members=defaultdict(set); slots=defaultdict(set)
    fixture = all(row.raw.get('fixture_kind') == 'synthetic_dry_run' for row in records)
    source_floor = 3 if fixture else minimum_sources
    if type(source_floor) is not int or source_floor < 3:
        raise ContractError('minimum source count must be at least three')
    for row in records:
        members[row.source_group].add(row.candidate_key); slots[row.source_group,row.state_id].add(row.candidate_slot)
    counts={len(values) for values in slots.values()}
    if len(counts)!=1 or min(counts)<2: raise ContractError('no common candidate grid')
    validate_grid(records,{row.repeat_id for row in records},counts.pop())
    members={group:sorted(map(list,keys)) for group,keys in members.items()}
    groups=sorted(members,key=lambda group:sha256([seed,group])); size=len(groups)
    assignments={}
    if size>=source_floor:
        train=min(max(1,round(.8*size)),size-2)
        assignments={group:('train' if index<train else 'test') for index,group in enumerate(groups)}
    result=dict(status='ready' if assignments else 'insufficient_development_sources',analysis_status='development_analysis',
        seed=seed,group_field='source_group',groups=groups,assignments=assignments,members=members,members_sha256=sha256(members),
        minimum_sources=source_floor,independent_confirmation=False,input_sha256=input_sha256,protocol_sha256=protocol_sha256)
    return result | {'manifest_sha256':sha256(result)}


def save_split(split,path):
    target=output_path_guard(path)
    with target.open('x',encoding='utf-8') as stream: json.dump(split,stream,indent=2,ensure_ascii=False)
    return target


def load_split(path,records=None,input_sha256=None,outcomes_sha256=None,protocol_sha256=None):
    payload=json.loads(Path(path).read_bytes()); digest=payload.get('manifest_sha256')
    if digest!=sha256({key:value for key,value in payload.items() if key!='manifest_sha256'}) or payload.get('independent_confirmation') is not False:
        raise ContractError('changed split or unverified confirmation')
    if records is not None and make_split(records,input_sha256=input_sha256,protocol_sha256=protocol_sha256)!=payload:
        raise ContractError('source allocation differs from deterministic split of the actual inputs')
    return payload


def partition_records(records,split):
    if split['status']!='ready': raise ContractError('split is not ready')
    groups={name:[] for name in ('train','test')}
    for row in records: groups[split['assignments'][row.source_group]].append(row)
    return groups
