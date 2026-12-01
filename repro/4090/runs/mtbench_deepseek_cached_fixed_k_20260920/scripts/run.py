import fcntl,math,subprocess,time
from common import *
from prepare import hashes
KS=[1,2,3,4,6,8]
PHYSICAL=int(subprocess.check_output(['nvidia-smi','-i','1','--query-gpu=memory.total','--format=csv,noheader,nounits'],text=True).strip())*2**20

def status(**kw):write(ROOT/'status.json',dict(updated_at=time.time(),**kw))
def run(b,k,slots,phase,path,requests='all',output=256,affinity='bound'):
    path=ROOT/path;path.mkdir(parents=True,exist_ok=True)
    job=dict(system='CACHED',experiment='hbm',k=k,slots=slots,hbm=b,output=output,phase=phase,out=str(path),requests=requests,context=8192)
    if affinity!='bound':job['affinity']=affinity
    if (path/'job.json').exists():assert json.loads((path/'job.json').read_text())==job
    if not (path/'complete.json').exists():
        if (path/'worker.log').exists():path.rename(path.with_name(path.name+f'.interrupted-{time.time_ns()}'));path.mkdir()
        write(path/'job.json',job)
        cmd=[str(PYTHONS['CACHED']),str(ROOT/'scripts/worker.py'),'--job',str(path/'job.json')];write(path/'launch_command.json',cmd)
        with (path/'worker.log').open('w') as f:
            env=environment()
            if affinity!='bound':env.pop('LD_PRELOAD',None)
            p=subprocess.Popen(cmd,cwd=REPOS['CACHED'],env=env,stdout=f,stderr=subprocess.STDOUT)
            status(state=phase,budget=b,k=k,slots=slots,path=str(path),pid=p.pid);rc=p.wait()
        if not (path/'complete.json').exists():write(path/'complete.json',dict(ok=False,status='error',error=f'Exit {rc} without completion'))
    r=json.loads((path/'complete.json').read_text());mem=path/'gpu_memory_summary.json'
    r.update(path=str(path),slots=slots,k=k,peak_bytes=json.loads(mem.read_text())['peak_bytes'] if mem.exists() else None)
    if not r['ok'] and r.get('status')!='cuda_oom':raise RuntimeError(str(r))
    return r

def calibrate(b,maximum=1092,revision=0):
    dest=ROOT/f'metadata/capacity_B{b}_r{revision}.json'
    if dest.exists():return json.loads(dest.read_text())
    limit=min(b*GIB,PHYSICAL)-GUARD;overhead=0;observations=[]
    previous=HOME/f'deepseek_budget_length_20260919/metadata/capacity_hbm_CACHED_B{b}.json'
    slots=min(maximum,json.loads(previous.read_text())['slots'] if previous.exists() else 1092)
    for attempt in range(44):
        batch=[run(b,k,slots,'calibration',f'calibration/B{b}/r{revision}/slots_{slots}/K{k}',['81','105']) for k in KS]
        observations.extend(batch);write(dest.with_suffix('.observations.json'),observations)
        successful=[r for r in batch if r['ok']]
        overhead=max([overhead]+[r['peak_bytes']-slots*EXPERT_BYTES for r in successful])
        if len(successful)<6:maximum=min(maximum,slots-26)
        candidate=min(maximum,26*math.floor((limit-overhead)/(26*EXPERT_BYTES)))
        safe=len(successful)==6 and max(r['peak_bytes'] for r in batch)<=limit
        if safe and slots==candidate:
            conf=dict(status='ok',slots=slots,limit_bytes=limit,noncache_bytes=overhead,guard_bytes=GUARD,evidence=batch,revision=revision);write(dest,conf);return conf
        if candidate<26:
            if slots!=26:slots=26;continue
            conf=dict(status='failed',reason='cuda_oom' if len(successful)<6 else 'budget_infeasible',evidence=batch);write(dest,conf);return conf
        if candidate==slots:candidate-=26
        slots=candidate
    raise RuntimeError('Calibration did not converge')

def main():
    lock=(ROOT/'runner.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert hashes()==json.loads((ROOT/'metadata/source_hashes.json').read_text())
    assert int(subprocess.check_output(['nvidia-smi','-i','1','--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True).strip())<100
    for k,n in [(1,7),(8,7),(8,19)]:
        r=run(24,k,416,'validation',f'validation/K{k}_N{n}',['81'],n);assert r['ok']
    for b in BUDGETS:
        accepted=ROOT/f'accepted/B{b}.json'
        if accepted.exists():continue
        maximum=1092
        for revision in range(43):
            conf=calibrate(b,maximum,revision)
            if conf['status']!='ok':write(accepted,dict(budget=b,**conf));break
            slots=conf['slots'];batch=[]
            for k in KS:
                r=run(b,k,slots,'formal',f'main/B{b}/r{revision}_slots_{slots}/K{k}');batch.append(r)
                if not r['ok'] or r['peak_bytes']>conf['limit_bytes']:break
            if len(batch)==6 and all(r['ok'] and r['peak_bytes']<=conf['limit_bytes'] for r in batch):
                write(accepted,dict(status='ok',budget=b,slots=slots,groups=batch,capacity=conf));break
            write(ROOT/f'rejected/B{b}_r{revision}.json',dict(groups=batch,reason='oom_or_admission_exceeded'))
            maximum=slots-26
            print(f'EXCEPTION B{b}: reducing common capacity to <= {maximum}',flush=True)
            if maximum<26:write(accepted,dict(status='failed',budget=b,reason='minimum_capacity_failed',evidence=batch));break
        print(f'BUDGET_COMPLETE B{b}',flush=True)
        subprocess.run([str(PYTHONS['CACHED']),str(ROOT/'scripts/report.py')],check=True)
    assert hashes()==json.loads((ROOT/'metadata/source_hashes.json').read_text())
    subprocess.run([str(PYTHONS['CACHED']),str(ROOT/'scripts/report.py'),'--final'],check=True)
    status(state='complete')
if __name__=='__main__':
    try:main()
    except Exception as e:status(state='needs_inspection',error=str(e));raise
