from __future__ import annotations
import argparse, fcntl, signal, subprocess, traceback
from common import *

def check_frozen():
    assert read(ROOT/'metadata/prepared.json')['ok']
    for path,ref in read(ROOT/'metadata/inherited_manifest.json').items():
        st=Path(path).stat()
        assert st.st_size==ref['size'] and st.st_mtime_ns==ref['mtime_ns'],f'Frozen input changed: {path}'
    for path,digest in read(ROOT/'metadata/local_manifest.json').items():
        assert sha(path)==digest,f'Supplement source/input changed: {path}'

def worker_command(job,path):
    cmd=[str(PYTHONS[job['system']]),str(SCRIPTS/'worker.py'),'--job',str(path)]
    if job['variant'] in ('taskset','three_dataset'):
        cpus=expected_affinity(job)
        cmd=['taskset','--cpu-list',f'{cpus[0]}-{cpus[-1]}',*cmd]
    return cmd

def run_cell(job,phase,retry):
    out=ROOT/phase/job_key(job);complete=out/'complete.json'
    if complete.exists() and read(complete).get('ok'):
        assert read(out/'environment.json')['worker_sha256']==sha(SCRIPTS/'worker.py')
        print('SKIP',phase,job_key(job),flush=True);return
    if out.exists():
        assert retry,f'Inspect existing failed/partial cell before --retry-failed: {out}'
        archive=ROOT/'rejected'/phase/(job_key(job)+'_'+str(time.time_ns()))
        archive.parent.mkdir(parents=True,exist_ok=True);out.rename(archive)
    check_frozen()
    used=int(subprocess.check_output(['nvidia-smi','-i',str(GPU),'--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True).strip())
    assert used<100,f'GPU{GPU} busy: {used} MiB'
    out.mkdir(parents=True)
    write(out/'job.json',dict(**job,phase=phase,output=64 if phase=='smoke' else 512,out=str(out)))
    cmd=worker_command(job,out/'job.json');env=job_environment(job)
    write(out/'launch.json',dict(command=cmd,environment={k:v for k,v in env.items() if k.startswith(('NANOVLLM_','OMP_','MKL_','OPENBLAS_','NUMEXPR_','CUDA_VISIBLE_','LD_PRELOAD'))},started_at=time.time()))
    print('START',phase,job_key(job),flush=True)
    with (out/'worker.log').open('w') as log:
        p=subprocess.Popen(cmd,env=env,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        write(ROOT/'status.json',dict(state='running',phase=phase,job=job,pid=p.pid,runner_pid=os.getpid(),started_at=time.time(),out=str(out)))
        try:
            while p.poll() is None:
                write(ROOT/'progress.json',dict(phase=phase,job=job,pid=p.pid,completed_requests=len(list(out.glob('*/result.json'))),updated_at=time.time()))
                time.sleep(5)
        except BaseException:
            os.killpg(p.pid,signal.SIGTERM)
            try:p.wait(timeout=15)
            except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);p.wait()
            raise
    write(out/'exit.json',dict(returncode=p.returncode,finished_at=time.time()))
    assert p.returncode==0 and complete.exists() and read(complete)['ok'],f'Cell failed: {out}'
    assert read(complete)['requests']==(2 if phase=='smoke' else 80)
    check_frozen();print('DONE',phase,job_key(job),flush=True)

def refresh():
    subprocess.run([str(PYTHONS['kt']),str(SCRIPTS/'report.py')],check=True,env=environment(1))

def main():
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=('smoke','formal','all'),default='all')
    p.add_argument('--variant',choices=('native','three_dataset','taskset'))
    p.add_argument('--model',choices=tuple(MODELS));p.add_argument('--system',choices=tuple(PYTHONS))
    p.add_argument('--threads',type=int,choices=THREADS);p.add_argument('--retry-failed',action='store_true')
    p.add_argument('--detach',action='store_true');a=p.parse_args()
    if a.detach:
        cmd=[sys.executable,str(Path(__file__).resolve()),*[x for x in sys.argv[1:] if x!='--detach']]
        with (ROOT/'main.log').open('a') as log:
            child=subprocess.Popen(cmd,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        write(ROOT/'launcher.json',dict(pid=child.pid,command=cmd,started_at=time.time(),log=str(ROOT/'main.log')))
        print('Launched',child.pid,flush=True);return
    lock=(ROOT/'runner.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    gpu_lock=(BASE/'benchmark_outputs/gpu1_cpu_threads_tpot.lock').open('a');fcntl.flock(gpu_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    check_frozen();plan=read(ROOT/'metadata/plan.json')
    jobs=[j for j in plan['jobs'] if all(getattr(a,k) is None or getattr(a,k)==j[k] for k in ('variant','model','system','threads'))]
    try:
        if a.stage in ('smoke','all'):
            for job in jobs:
                run_cell(job,'smoke',a.retry_failed);refresh()
        if a.stage in ('formal','all'):
            for job in jobs:
                out=ROOT/'smoke'/job_key(job)
                assert read(out/'complete.json')['ok'] and read(out/'environment.json')['worker_sha256']==sha(SCRIPTS/'worker.py')
            write(ROOT/'metadata/formal_started.json',dict(time=time.time(),script_sha256={str(p):sha(p) for p in SCRIPTS.glob('*.py')}))
            for job in jobs:
                run_cell(job,'formal',a.retry_failed);refresh()
        done=sum((ROOT/'formal'/job_key(j)/'complete.json').exists() and read(ROOT/'formal'/job_key(j)/'complete.json').get('ok',False) for j in plan['jobs'])
        write(ROOT/'status.json',dict(state='complete' if done==len(plan['jobs']) else 'selected_stage_complete',formal_cells=done,updated_at=time.time()))
    except BaseException:
        write(ROOT/'status.json',dict(state='needs_inspection',error=traceback.format_exc(),updated_at=time.time()));raise

if __name__=='__main__':main()
