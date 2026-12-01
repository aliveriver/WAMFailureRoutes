"""Independently derive event labels from whitelisted frozen HDF5 runs (no project imports)."""
import argparse
import gzip
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path('/srv/wam/data/WAMFailureRoutes/headroom_event_chain_20261123')
PARTS = {'fit', 'calibration', 'validation', 'development'}
LABELS = ['success', 'E_contact', 'E_lift', 'E_hold', 'E_drop', 'start_contact', 'start_lifted',
          'block_contact', 'block_lift', 'block_hold', 'block_drop', 'ordered_drop',
          'zero_fingers_ordered_drop', 'first_contact_onset', 'first_lift_onset', 'first_success_frame']


def need(test, why):
    if not test:
        raise ValueError(why)


def bound(path, expected):
    raw = path.read_bytes(); need(hashlib.sha256(raw).hexdigest() == expected, str(path))
    return json.loads(raw)


def segments(mask):
    edges = np.diff(np.r_[False, mask, False].astype('int8'))
    starts = np.flatnonzero(edges == 1)
    ends = np.flatnonzero(edges == -1)
    return tuple(zip(starts, ends))


def evaluate(z, contact, command, rest_z):
    two = np.all(contact, axis=1); lifted = z >= rest_z + .03
    holds = segments(two); lifts = segments(lifted)
    longest = max((end - start for start, end in holds), default=0)
    first_contact = next((start for start, end in holds if end - start >= 3), -1)
    first_lift = next((start for start, end in lifts if end - start >= 3), -1)
    closed = np.r_[False, command > .5]
    frozen_drop = ordered_drop = strictly_lost = False
    for loose_test, total in [(~two, False), (~contact.any(axis=1), True)]:
        for start, end in segments(lifted & closed & loose_test):
            if end-start < 5:
                continue
            heights = z[start:end]
            ordered = np.max(np.maximum.accumulate(heights) - heights) >= .02
            if total:
                strictly_lost |= ordered
            else:
                frozen_drop |= np.ptp(heights) >= .02
                ordered_drop |= ordered
    return [int(x) for x in (longest >= 3, first_lift >= 0, longest, frozen_drop, two[0], lifted[0],
                             ordered_drop, strictly_lost, first_contact, first_lift)]


def collect():
    import h5py
    plan = bound(ROOT/'stage2/protocol.json', 'cdeec089288c5c151379b51e2043d50a34bff3b98add4550e5765c9ae0a28e02')
    old = bound(ROOT/'stage1/protocol.json', plan['bound_files']['stage1/protocol.json'])
    heights = bound(ROOT/'stage0/events/initial_heights.json', plan['bound_files']['stage0/events/initial_heights.json'])['heights']
    states = []; groups = {}; states_by_layer = {'M': plan['m_states'], **plan['optional_fs_states']}
    for layer, size in [('M',30),('F',8),('S',32)]:
        ids = states_by_layer[layer]; need(ids == old['order'][layer][:size] and len(ids)==size, layer)
        details = old['details'][layer][:size]; need(ids == [r['state_id'] for r in details], 'order')
        for row in details:
            need(row['partition'] in PARTS and re.fullmatch(r'state_[a-f0-9]{32}',row['state_id']), 'unaudited state')
            states.append({k:row[k] for k in ['state_id','source_group','partition','decision_step','task']} | {'layer':layer})
            groups[row['state_id']] = row['source_group']
    need(len(states)==len(groups)==70, 'duplicate states')
    payload = {'meta':states,'labels':LABELS,'layout':'[state in frozen order][slot][rep-1][label]; offset slots start at 1, add native slot 0'}
    for name, stage, count in [('native','stage1',4),('offset','stage2',6)]:
        grid = np.full((70,count,8,len(LABELS)), -12345, dtype=np.int16)
        runroot = ROOT/stage/'runs'; need(runroot.resolve(strict=True)==runroot and {p.name for p in runroot.iterdir()}==set(groups), 'run root changed')
        for number,row in enumerate(states):
            state_dir = runroot/row['state_id']; need(state_dir.resolve(strict=True)==state_dir, 'state symlink')
            for rep in range(1,9):
                directory = state_dir/f'r{rep}'; need(directory.resolve(strict=True)==directory,'rep symlink')
                paths = list(directory.glob('*.hdf5')); need(len(paths)==count, f'wrong cell count: {directory}')
                for path in paths:
                    need(path.resolve(strict=True)==path and not 'partial' in path.name, 'unexpected run path')
                    with h5py.File(path,'r') as handle:
                        meta=json.loads(handle.attrs['metadata']); need(all(meta[k]==row[k] for k in ['state_id','source_group','partition','decision_step','task']), path)
                        slot=meta['candidate_slot'] if name=='native' else meta['offset_slot']-1
                        need(0<=slot<count and meta['repetition']==rep and grid[number,slot,rep-1,0]==-12345, path)
                        truth=handle['truth/success'][:].astype(bool); contact=handle['truth/finger_contacts'][:].astype(bool)
                        z=handle['truth/object_pose'][:,2]; command=handle['actions/full_executed'][:,6]
                    need(len(truth)==len(command)==meta['steps'] and len(truth)+1==len(z)==len(contact) and contact.shape[1]==2, path)
                    success=int(truth.any()); need(success==int(meta['terminal_success']), path)
                    first=int(np.flatnonzero(truth)[0])+1 if success else -1
                    full=evaluate(z,contact,command,heights[row['source_group']]); prefix=evaluate(z[:17],contact[:17],command[:16],heights[row['source_group']])
                    grid[number,slot,rep-1]=[success, *full[:4], full[4], full[5],
                                              *prefix[:4], full[6], full[7], full[8], full[9], first]
        need(np.all(grid!=-12345), 'incomplete grid'); payload[name]=grid.tolist()
    return payload


def main():
    need(segments([1, 1, 0, 1]) == ((0, 2), (3, 4)) and segments([0, 1, 1, 0]) == ((1, 3),), 'frame indexing')
    zz = np.array([0., .040, .046, .052, .059, .064]); contacts = np.zeros((6, 2), dtype=bool)
    q = evaluate(zz, contacts, np.ones(5), 0.)
    need(q[3] == 1 and q[6] == q[7] == 0 and q[9] == 1, 'unordered range vs drawdown')
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--worker',action='store_true'); args=parser.parse_args()
    if args.worker:
        print(json.dumps(collect(),separators=(',',':'))); return
    path=Path(__file__).resolve(); cmd=['ssh','-o','BatchMode=yes','-o','StrictHostKeyChecking=yes','-o','UpdateHostKeys=no',
        'server.example.invalid','env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 /srv/wam/user/LIBERO-plus/.venv/bin/python -B - --worker']
    response=subprocess.run(cmd,input=path.read_bytes(),stdout=subprocess.PIPE,check=True,timeout=900).stdout
    doc=json.loads(response); need(len(doc['meta'])==70 and len(doc['native'])==len(doc['offset'])==70,'payload')
    out=path.with_name('raw_metrics.json.gz'); out.write_bytes(gzip.compress(response,mtime=0)); print(out,hashlib.sha256(response).hexdigest())


if __name__=='__main__':
    main()
