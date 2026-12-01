"""Fresh native Kc=4 regression on the data host; store files in anonymous RAM only."""

import argparse
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys


CHAIN = Path('/srv/wam/data/WAMFailureRoutes/headroom_event_chain_20261123')


def worker():
    native = CHAIN / 'stage1'
    frozen = CHAIN / 'stage2'
    sources = frozen / 'analysis_sources'
    plan = json.loads((frozen / 'protocol.json').read_bytes())
    for name, expected in plan['analysis_sha256'].items():
        if hashlib.sha256((sources / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f'analysis digest mismatch: {name}')
    sys.path[:0] = [str(sources), str(CHAIN / 'stage0/events')]
    import run_analysis
    import gate
    import make_report
    for module in (run_analysis, gate, make_report):
        if Path(module.__file__).parent != sources:
            raise ValueError(f'unexpected imported module: {module.__file__}')
    make_report.HERE = native
    outputs = {name: os.memfd_create(name) for name in ('results.json','gate.json','report.md')}
    files = {name: f'/proc/self/fd/{number}' for name, number in outputs.items()}
    flags = ['--root', str(native), '--protocol', str(native/'protocol.json'), '--manifest', str(CHAIN/'stage0/candidates.json'),
             '--heights', str(CHAIN/'stage0/events/initial_heights.json')]
    log = io.StringIO()
    with contextlib.redirect_stdout(log):
        sys.argv = ['run_analysis.py', *flags, '--inblock', str(CHAIN/'stage0/events/events_r0.csv'), '--out', files['results.json']]
        run_analysis.main()
        sys.argv = ['gate.py', *flags, '--results', files['results.json'], '--out', files['gate.json']]
        gate.main()
        sys.argv = ['make_report.py', '--results', files['results.json'], '--gate', files['gate.json'], '--baseline', str(CHAIN/'stage0/baseline.json'), '--out', files['report.md']]
        make_report.main()
    result = {'method':'frozen parametric sources; whitelisted stage1; memfd outputs; current evidence vs fresh bytes', 'files':{}}
    for name, path in files.items():
        fresh, delivered = Path(path).read_bytes(), (native / name).read_bytes()
        result['files'][name] = {'byte_equal':fresh == delivered,'bytes_fresh':len(fresh),'bytes_ref':len(delivered),
                                 'sha256_fresh':hashlib.sha256(fresh).hexdigest(),'sha256_ref':hashlib.sha256(delivered).hexdigest()}
        os.close(outputs[name])
    return result


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument('--worker',action='store_true')
    if args.parse_args().worker:
        print(json.dumps(worker())); return
    path = Path(__file__).resolve()
    command = ['ssh','-o','BatchMode=yes','-o','StrictHostKeyChecking=yes','-o','UpdateHostKeys=no','server.example.invalid',
               "env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' MUJOCO_EGL_DEVICE_ID=-1 /srv/wam/user/LIBERO-plus/.venv/bin/python -B - --worker"]
    output = subprocess.run(command, input=path.read_bytes(),stdout=subprocess.PIPE,check=True,timeout=900)
    result = json.loads(output.stdout)
    path.with_name('native_regression_replay.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print({name:value['byte_equal'] for name,value in result['files'].items()})


if __name__=='__main__':
    main()
