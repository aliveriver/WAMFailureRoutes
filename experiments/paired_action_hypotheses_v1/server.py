"""Single reviewed deployment entry. GPU work only in a supervised, explicitly budgeted child."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import secrets
import shutil
import signal
import subprocess
import sys
import time

from .core import file_sha256, package_code_sha256, sha256
from .historical import CHAIN, need, prepare, save
from .server_deps import LEGACY, MODEL_PY, REPO, RUNS, SIM_PY, dependencies

PACKAGE = 'experiments.paired_action_hypotheses_v1'
PROTOCOL = Path(__file__).with_name('protocol.json')
GPU_PHASES = ('forecast-smoke','forecast','rollout-smoke','rollout')
MIN_START_FREE_MIB = 10 * 1024


def storage(extra_bytes):
    used=int(subprocess.check_output(['du','-sB1',str(CHAIN.parent)],text=True,timeout=600).split()[0])
    free=shutil.disk_usage(CHAIN.parent).free
    need(used+extra_bytes<=256*2**30 and free-extra_bytes>=30*2**30, f'storage blocked: {used=} {free=} {extra_bytes=}')
    return dict(used=used,free=free,projected=extra_bytes)


def inventory():
    sys.path.insert(0,str(CHAIN/'stage2'))
    import gpu_preflight
    return gpu_preflight


def mapping(index):
    gpu=inventory(); from egl_uuid import checked_egl_uuid
    selected=cards(gpu)[index]; cuda=gpu.checked_cuda(); egl=checked_egl_uuid(index,selected)
    need(cuda['uuid']==egl['uuid']==selected['uuid'] and cuda['pci']==egl['pci']==gpu.pci(selected['pci.bus_id']), 'CUDA/EGL physical identity mismatch')
    print('PAIRED_MAPPING '+json.dumps({'cuda':cuda,'egl':egl}),flush=True)


def group_pids(pgid):
    rows=subprocess.check_output(['ps','-e','-o','pid=,pgid='],text=True)
    return {int(pid) for pid,group in map(str.split,rows.splitlines()) if int(group)==pgid}


def cards(gpu):
    fields='index,name,uuid,pci.bus_id,memory.free,temperature.gpu,compute_mode'.split(',')
    rows=gpu.smi('--query-gpu='+','.join(fields),'--format=csv,noheader,nounits')
    return {int(row[0]):dict(zip(fields,row)) for row in csv.reader(rows.splitlines(),skipinitialspace=True)}


def eligible(card):
    return card['memory.free'].isdigit() and int(card['memory.free'])>=MIN_START_FREE_MIB


def select_card(samples):
    choices=[(-int(card['memory.free']),index) for index,card in samples.items() if eligible(card)]
    need(choices,'WAIT_GPU: no compatible GPU with sufficient free memory')
    return min(choices)[1]


def own_memory(gpu, uuid, pids):
    try:
        rows=gpu.smi('--query-compute-apps=gpu_uuid,pid,used_memory','--format=csv,noheader,nounits')
    except (OSError, subprocess.SubprocessError):
        return 0
    usage={}
    for row in csv.reader(rows.splitlines(),skipinitialspace=True):
        if len(row)==3 and row[0]==uuid and row[1].isdigit() and int(row[1]) in pids and row[2].isdigit():
            usage[int(row[1])]=int(row[2])
    return sum(usage.values())


def check_card(initial, current, *, prelaunch=False):
    need(all(initial[key]==current[key] for key in ('uuid','pci.bus_id')), 'GPU physical identity changed')
    if prelaunch:
        need(eligible(current),f'GPU launch requires at least {MIN_START_FREE_MIB} MiB free: {current=}')


def completed_attempts(run):
    attempts=run/'attempts'
    if not attempts.exists(): return []
    history=[]
    for path in sorted(attempts.iterdir()):
        need((path/'closed.json').is_file(), f'prior attempt has no durable end/budget; review {path}, do not restart')
        item=json.loads((path/'closed.json').read_bytes())
        need(item.get('completed') is True, f'prior attempt did not complete; preserve and review {path}, do not retry in this run')
        history.append(item)
    return history


def total_charged_gpu_seconds():
    total=0.0
    if not RUNS.exists(): return total
    for run in RUNS.iterdir():
        attempts=run/'attempts'
        if not run.is_dir() or not run.name.startswith('paired_') or not attempts.exists(): continue
        for path in attempts.iterdir():
            need((path/'closed.json').is_file(),
                 f'prior GPU attempt has no durable budget record; inspect {path} before any new run')
            record=json.loads((path/'closed.json').read_bytes())
            charged=record.get('charged_seconds')
            need(type(charged) in (int,float) and math.isfinite(charged) and charged>=0,
                 f'invalid GPU charge record: {path}')
            total+=charged
    return total


def phase_inputs(run, phase):
    from .trials import frozen
    files=['references.json','preexecution.jsonl','split.json','training.jsonl','calibration.json']
    if phase in GPU_PHASES:
        replay_path=run/'cpu_replay_analysis.json'; replay_seal_path=run/'cpu_replay_seal.json'
        replay=json.loads(replay_path.read_bytes()); replay_seal=json.loads(replay_seal_path.read_bytes())
        need(replay.get('status')=='development_historical_replay' and
             replay_seal=={'analysis_sha256':file_sha256(replay_path),'code_sha256':package_code_sha256(),
                           'protocol_sha256':file_sha256(PROTOCOL)},
             'CPU replay output is absent, invalid or not sealed by this release')
        files.extend(('cpu_replay_analysis.json','cpu_replay_seal.json'))
    if phase.startswith('rollout'):
        frozen(run); files.append('frozen_trials.json')
    doc=json.loads((run/'preparation_seal.json').read_bytes())
    protocol_hash=file_sha256(PROTOCOL)
    need(all(file_sha256(run/name)==doc['files'][name] for name in files[:5]+['budget.json']) and doc['code_sha256']==package_code_sha256(),'CPU-prepared inputs or budget changed')
    need(doc.get('protocol_sha256')==protocol_hash,'reviewed release protocol changed after CPU preparation')
    return {**{name:file_sha256(run/name) for name in files},'release_protocol_sha256':protocol_hash,
            'release_code_sha256':package_code_sha256()}


def inputs_unchanged(run, inputs):
    return all(file_sha256(run/name)==digest for name,digest in inputs.items()
               if not name.startswith('release_'))


def supervise(run,phase):
    from controlled_consequence import child_environment
    gpu=inventory(); attempts=run/'attempts'; attempts.mkdir(exist_ok=True)
    history=completed_attempts(run)
    previous=total_charged_gpu_seconds(); config=json.loads((run/'budget.json').read_bytes())
    need(0<config['gpu_cap_hours']<=8,'invalid sealed GPU budget'); remaining=config['gpu_cap_hours']*3600-previous
    need(remaining>=120, 'insufficient remaining GPU budget')
    done={item['phase'] for item in history if item['completed']}
    required={'forecast':{'forecast-smoke'},'rollout-smoke':{'forecast'},'rollout':{'rollout-smoke'}}.get(phase,set())
    need(required<=done and phase not in done,'phase missing prerequisite or already complete')
    inputs=phase_inputs(run,phase); disk=storage(8*2**30); attempt=attempts/f'{len(history)+1:03d}_{phase}'; attempt.mkdir()
    for folder in ('protocol',): (attempt/folder).mkdir()
    result={'phase':phase,'completed':False,'charged_seconds':0,'sharing_policy':'free_memory','peak_delta_mib':0,'code_sha256':package_code_sha256()}
    index=None; clock=None; proc=None; samples=(attempt/'samples.jsonl').open('x',encoding='utf-8',buffering=1)
    supervisor_token=secrets.token_urlsafe(32)
    save(attempt/'supervisor_authorization.json',dict(attempt=str(attempt.resolve()),run=str(run.resolve()),phase=phase,
         parent_pid=os.getpid(),code_sha256=package_code_sha256(),protocol_sha256=inputs['release_protocol_sha256'],
         token_sha256=hashlib.sha256(supervisor_token.encode()).hexdigest()))
    def record(sample):
        samples.write(json.dumps(sample,ensure_ascii=False)+'\n'); samples.flush(); os.fsync(samples.fileno())
    try:
        samples_by_card=cards(gpu); record({'before':samples_by_card,'inputs':inputs,'disk':disk,'prior_seconds':previous})
        family=phase.split('-')[0]
        index=select_card(samples_by_card); initial=samples_by_card[index]
        result.update(physical_index=index,uuid=initial['uuid'],min_start_free_mib=MIN_START_FREE_MIB)
        plan=json.loads((REPO/'plans/libero_spatial_action_consequence_20261116.json').read_bytes()); env=child_environment(dict(root=attempt,plan=plan,repository=REPO),dict(index=str(index)))
        env.update(CUDA_DEVICE_ORDER='PCI_BUS_ID',PAIRED_ATTEMPT_DIR=str(attempt),PAIRED_SUPERVISOR_TOKEN=supervisor_token,
                   CONTROLLED_JOB_ID=attempt.name,HF_HUB_OFFLINE='1',LIBERO_CONFIG_PATH=env['LIBERO_CONFIG_PATH'])
        need(env['CUDA_VISIBLE_DEVICES']==env['MUJOCO_EGL_DEVICE_ID']==str(index),'ambiguous device mapping')
        clock=time.monotonic(); deadline=clock+remaining-30
        command=[str(SIM_PY),'-B','-m',PACKAGE+'.server','_mapping','--run',str(run)]
        with (attempt/'mapping.log').open('x') as log:
            subprocess.run(command,cwd=REPO,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=min(85,max(1,remaining-30)),check=True)
        need('PAIRED_MAPPING ' in (attempt/'mapping.log').read_text(),'missing device proof')
        check=cards(gpu)[index]; record({'prelaunch':check}); check_card(initial,check,prelaunch=True)
        interp=MODEL_PY if family=='forecast' else SIM_PY
        with (attempt/'worker.log').open('x') as log:
            proc=subprocess.Popen([str(interp),'-B','-m',PACKAGE+'.server','_'+phase,'--run',str(run)],cwd=REPO,env=env,
                                  start_new_session=True,stdout=log,stderr=subprocess.STDOUT)
            while proc.poll() is None:
                need(time.monotonic()<deadline,'GPU budget deadline'); own=group_pids(proc.pid)
                need(package_code_sha256()==result['code_sha256'] and
                     file_sha256(PROTOCOL)==inputs['release_protocol_sha256'],
                     'reviewed code or protocol changed during supervised GPU phase')
                need(inputs_unchanged(run,inputs),'sealed phase inputs changed during supervised GPU phase')
                current_mib=own_memory(gpu,initial['uuid'],own); card=cards(gpu)[index]
                record({'gpu':{'selected':card},'job_pids':sorted(own),'own_mib':current_mib})
                check_card(initial,card)
                need(shutil.disk_usage(CHAIN.parent).free>=30*2**30, 'disk reserve exhausted')
                result['peak_delta_mib']=max(result['peak_delta_mib'],current_mib)
                try: proc.wait(timeout=min(7,max(.1,deadline-time.monotonic())))
                except subprocess.TimeoutExpired: pass
            need(proc.returncode==0,f'worker failed: {attempt}/worker.log')
        if family=='forecast':
            peaks_bytes=[int(line.split()[-1]) for line in (attempt/'worker.log').read_text().splitlines() if line.startswith('PAIRED_PEAK_RESERVED ')]
        else:
            from .core import read_rows
            log=attempt/'logs/model_queries.jsonl'; peaks_bytes=[item['reply']['peak_reserved_bytes'] for item in read_rows(log)] if log.exists() else []
        if peaks_bytes:
            result['torch_peak_reserved_mib']=math.ceil(max(peaks_bytes)/2**20)
            result['peak_delta_mib']=max(result['peak_delta_mib'],result['torch_peak_reserved_mib'])
        need(package_code_sha256()==result['code_sha256'] and
             file_sha256(PROTOCOL)==inputs['release_protocol_sha256'],
             'reviewed code or protocol changed before supervised phase completion')
        need(inputs_unchanged(run,inputs),'sealed phase inputs changed before supervised phase completion')
        result['completed']=True
    except BaseException as error:
        result['error']=str(error); raise
    finally:
        if proc is not None and group_pids(proc.pid):
            try:
                os.killpg(proc.pid,signal.SIGTERM); time.sleep(1)
                if group_pids(proc.pid): os.killpg(proc.pid,signal.SIGKILL)
            except ProcessLookupError: pass
            proc.wait(timeout=10)
        if clock is not None: result['charged_seconds']=time.monotonic()-clock
        try:
            if index is not None: record({'end':cards(gpu)[index]})
        finally:
            samples.close(); save(attempt/'closed.json',result)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('phase',choices=['prepare','cpu-replay','freeze','score',*GPU_PHASES,'_mapping',*['_'+name for name in GPU_PHASES]])
    parser.add_argument('--run',type=Path,required=True); parser.add_argument('--gpu-hours',type=float); args=parser.parse_args(argv)
    need(sys.platform.startswith('linux') and Path.cwd().resolve()==REPO.resolve(),'server commands require the verified Linux checkout')
    run=args.run.resolve(); need(run.parent==RUNS.resolve() and run.name.startswith('paired_') and run==args.run,'use a dedicated absolute Data3 run directory')
    if args.phase.startswith('_'):
        attempt=require_supervised_child(args.phase[1:],run)
        if args.phase=='_mapping': mapping(int(os.environ['MUJOCO_EGL_DEVICE_ID']))
        elif args.phase.startswith('_forecast'):
            from .imagined import cache_futures
            cache_futures(run,smoke=args.phase.endswith('smoke'))
        else:
            from .trials import acquire
            acquire(run,smoke=args.phase.endswith('smoke'))
        return
    import fcntl
    RUNS.mkdir(exist_ok=True); need(not RUNS.is_symlink(), 'unexpected output symlink')
    with (RUNS/'.serial.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if args.phase=='prepare':
            need(args.gpu_hours is not None and 0<args.gpu_hours<=8,'set an explicit new budget >0 and <=8 GPU hours')
            need(not run.exists(), 'prepare requires a new run directory')
            storage(2*2**30); protocol_hash=file_sha256(PROTOCOL); code_hash=package_code_sha256()
            deploy=dependencies(); prepare(run)
            need(file_sha256(PROTOCOL)==protocol_hash and package_code_sha256()==code_hash,
                 'reviewed release changed during CPU preparation')
            prepared=['references.json','preexecution.jsonl','split.json','training.jsonl','calibration.json']
            save(run/'budget.json',{'gpu_cap_hours':args.gpu_hours})
            save(run/'preparation_seal.json',dict(files={name:file_sha256(run/name) for name in prepared+['budget.json']},
                 code_sha256=code_hash,protocol_sha256=protocol_hash,deployment=deploy)); return
        need(run.is_dir() and args.gpu_hours is None, 'do not change an existing run budget')
        if args.phase=='cpu-replay':
            from .historical import cpu_replay
            phase_inputs(run,'cpu'); cpu_replay(run)
            analysis=run/'cpu_replay_analysis.json'
            save(run/'cpu_replay_seal.json',dict(analysis_sha256=file_sha256(analysis),
                 code_sha256=package_code_sha256(),protocol_sha256=file_sha256(PROTOCOL)))
        elif args.phase in GPU_PHASES:
            need((run/'cpu_replay_analysis.json').is_file(), 'CPU replay required before GPU')
            def cancel(signum, frame): raise InterruptedError(f'job interrupted by signal {signum}')
            signal.signal(signal.SIGTERM,cancel); signal.signal(signal.SIGHUP,cancel)
            dependencies(); supervise(run,args.phase)
        elif args.phase=='freeze':
            need(any(item['phase']=='forecast' for item in completed_attempts(run)),
                 'full supervised Cosmos forecast must complete before freezing predictions/candidates')
            from .trials import freeze
            phase_inputs(run,'cpu'); freeze(run)
        elif args.phase=='score':
            from .trials import score
            need(any(item['phase']=='rollout' for item in completed_attempts(run)), 'full rollout not complete')
            score(run)


def require_supervised_child(phase,run):
    from .historical import need
    attempt_value=os.environ.get('PAIRED_ATTEMPT_DIR','')
    token=os.environ.get('PAIRED_SUPERVISOR_TOKEN','')
    need(bool(attempt_value and token),'GPU child must be launched by the budget supervisor')
    attempt=Path(attempt_value).resolve(strict=True)
    need(attempt.parent==run/'attempts' and attempt.is_dir() and not (attempt/'closed.json').exists(),
         'invalid or closed supervised attempt')
    authorization=json.loads((attempt/'supervisor_authorization.json').read_bytes())
    need(authorization.get('attempt')==str(attempt) and authorization.get('run')==str(run) and
         authorization.get('parent_pid')==os.getppid() and authorization.get('code_sha256')==package_code_sha256() and
         authorization.get('protocol_sha256')==file_sha256(PROTOCOL) and
         authorization.get('token_sha256')==hashlib.sha256(token.encode()).hexdigest() and
         authorization.get('phase') in GPU_PHASES and (phase=='mapping' or authorization.get('phase')==phase),
         'supervisor authorization does not match this child')
    command=Path(f'/proc/{os.getppid()}/cmdline')
    need(command.is_file(),'cannot verify supervisor process')
    arguments=[value.decode(errors='replace') for value in command.read_bytes().split(b'\0') if value]
    need(PACKAGE+'.server' in arguments and authorization['phase'] in arguments and '--run' in arguments and str(run) in arguments,
         'parent process is not the matching budget-supervisor command')
    return attempt


if __name__=='__main__': main()
