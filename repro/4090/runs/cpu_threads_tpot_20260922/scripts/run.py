from __future__ import annotations
import argparse, fcntl, subprocess, traceback
from common import *

def key(job): return f"{job['model']}/{job['system']}/T{job['threads']:02d}"
def scripts_hashes(): return {str(p):sha(p) for p in SCRIPTS.glob('*.py')}

def check_frozen():
    assert read(ROOT/'metadata/prepared.json')['ok']
    for manifest in ('model_manifest.json','source_manifest.json'):
        for path, ref in read(ROOT/'metadata'/manifest).items():
            p=Path(path);st=p.stat()
            assert st.st_size==ref['size'] and st.st_mtime_ns==ref['mtime_ns'],f'Frozen input changed: {path}'
    if (ROOT/'metadata/formal_scripts.json').exists():
        assert read(ROOT/'metadata/formal_scripts.json')==scripts_hashes(),'Scripts changed after formal freeze'

def run_cell(job, phase, retry):
    out=ROOT/phase/key(job); complete=out/'complete.json'
    if complete.exists() and read(complete).get('ok'):
        assert read(out/'environment.json')['worker_sha256']==sha(SCRIPTS/'worker.py'),'Completed cell uses different worker'
        print('SKIP',phase,key(job),flush=True);return
    if out.exists():
        assert retry, f'Failed/partial cell exists: {out}; inspect, then use --retry-failed'
        archive=ROOT/'rejected'/phase/(key(job)+'_'+str(time.time_ns()))
        archive.parent.mkdir(parents=True,exist_ok=True);out.rename(archive)
    check_frozen()
    used=int(subprocess.check_output(['nvidia-smi','-i',str(GPU),'--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True).strip())
    assert used<100, f'GPU {GPU} busy: {used} MiB; do not overlap external inference'
    out.mkdir(parents=True)
    values=dict(**job,phase=phase,output=64 if phase=='smoke' else 512,out=str(out))
    write(out/'job.json',values)
    cmd=[str(PYTHONS[job['system']]),str(SCRIPTS/'worker.py'),'--job',str(out/'job.json')]
    env=environment(job['threads'])
    recorded={k:env[k] for k in (*ENV_THREADS,'OMP_DYNAMIC','CUDA_VISIBLE_DEVICES','HF_HUB_OFFLINE','TRANSFORMERS_OFFLINE','TOKENIZERS_PARALLELISM')}
    write(out/'launch.json',dict(command=cmd,environment=recorded,started_at=time.time()))
    print('START',phase,key(job),flush=True)
    with (out/'worker.log').open('w') as f:
        p=subprocess.Popen(cmd,env=environment(job['threads']),cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
        write(ROOT/'status.json',dict(state='running',phase=phase,job=job,pid=p.pid,runner_pid=os.getpid(),started_at=time.time(),out=str(out)))
        try:
            while p.poll() is None:
                write(ROOT/'progress.json',dict(phase=phase,job=job,pid=p.pid,completed_requests=len(list(out.glob('*/result.json'))),updated_at=time.time()))
                time.sleep(5)
        except BaseException:
            import signal
            os.killpg(p.pid,signal.SIGTERM)
            try:p.wait(timeout=15)
            except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);p.wait()
            raise
    write(out/'exit.json',dict(returncode=p.returncode,finished_at=time.time()))
    assert p.returncode==0 and complete.exists() and read(complete)['ok'],f'Cell failed: {out}'
    assert read(complete)['requests']==(2 if phase=='smoke' else 80)
    check_frozen()
    print('DONE',phase,key(job),flush=True)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--stage',choices=('smoke','formal','all'),default='all')
    parser.add_argument('--model',choices=tuple(MODELS));parser.add_argument('--system',choices=tuple(PYTHONS))
    parser.add_argument('--threads',type=int,choices=THREADS);parser.add_argument('--retry-failed',action='store_true')
    parser.add_argument('--detach',action='store_true',help='Run independently and write main.log / launcher.json')
    parser.add_argument('--wait-for-runner',action='store_true',help='Queue behind the current experiment runner')
    args=parser.parse_args()
    if args.detach:
        cmd=[sys.executable,str(Path(__file__).resolve()),*[x for x in sys.argv[1:] if x!='--detach']]
        with (ROOT/'main.log').open('a') as log:
            proc=subprocess.Popen(cmd,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        write(ROOT/'launcher.json',dict(pid=proc.pid,command=cmd,started_at=time.time(),log=str(ROOT/'main.log')))
        print(f'Launched PID {proc.pid}; follow {ROOT}/status.json and main.log',flush=True)
        return
    lock=(ROOT/'runner.lock').open('a')
    while True:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);break
        except BlockingIOError:
            if not args.wait_for_runner:raise
            time.sleep(5)
    gpu_lock=(BASE/'benchmark_outputs/gpu1_cpu_threads_tpot.lock').open('w');fcntl.flock(gpu_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    check_frozen()
    jobs=[j for j in read(ROOT/'metadata/plan.json')['jobs'] if all(getattr(args,k) is None or getattr(args,k)==j[k] for k in ('model','system','threads'))]
    try:
        if args.stage in ('smoke','all'):
            for job in jobs:run_cell(job,'smoke',args.retry_failed)
        if args.stage in ('formal','all'):
            for job in jobs:
                smoke=ROOT/'smoke'/key(job)
                assert read(smoke/'complete.json')['ok'],f'Missing passing smoke: {smoke}'
                assert read(smoke/'environment.json')['worker_sha256']==sha(SCRIPTS/'worker.py')
            frozen=ROOT/'metadata/formal_scripts.json'
            if not frozen.exists():write(frozen,scripts_hashes())
            for job in jobs:
                run_cell(job,'formal',args.retry_failed)
                subprocess.run([str(PYTHONS['kt']),str(SCRIPTS/'report.py')],check=True,env=environment(1))
        finished=sum((ROOT/'formal'/key(j)/'complete.json').exists() and read(ROOT/'formal'/key(j)/'complete.json').get('ok',False) for j in read(ROOT/'metadata/plan.json')['jobs'])
        write(ROOT/'status.json',dict(state='complete' if finished==30 else 'selected_stage_complete',formal_cells=finished,updated_at=time.time()))
    except BaseException:
        error=traceback.format_exc();write(ROOT/'status.json',dict(state='needs_inspection',error=error,updated_at=time.time()))
        raise

if __name__=='__main__':main()
