"""Serial, resumable capacity calibration and formal groups. Failed attempts are immutable."""
import fcntl,math,subprocess,time
from common import *
PHYSICAL=int(subprocess.check_output(['nvidia-smi','-i','1','--query-gpu=memory.total','--format=csv,noheader,nounits']).decode().strip())*2**20
MAXIMUM={'CACHED':1092,'MoE-SpAc':256,'KTransformers':0}
QUANTUM={'CACHED':26,'MoE-SpAc':1,'KTransformers':1}
def announce(s):print(time.strftime('%Y-%m-%d %H:%M:%S'),s,flush=True)
def status(**kw):write(ROOT/'status.json',dict(updated_at=time.time(),**kw))
def gguf(slots):
    out=ROOT/'models'/f'slots_{slots}.gguf'
    if not out.with_suffix('.capacity.json').exists():
        with (ROOT/'gguf.log').open('a') as f:
            subprocess.run([str(PYTHONS['MoE-SpAc']),str(ROOT/'scripts/gguf_capacity.py'),'--slots',str(slots),'--out',str(out)],stdout=f,stderr=subprocess.STDOUT,check=True)
    return out

def run(system,exp,slots,budget,output,phase,path,requests='all',probe=False):
    path=ROOT/path;path.mkdir(parents=True,exist_ok=True)
    job=dict(system=system,experiment=exp,slots=slots,hbm=budget,output=output,phase=phase,out=str(path),requests=requests,probe=probe,context=(4096 if system=='KTransformers' else 8192) if exp=='hbm' else 8704)
    if system=='MoE-SpAc':job['gguf']=str(gguf(slots))
    old=path/'job.json'
    if old.exists():assert json.loads(old.read_text())==job,f'Conflicting resume configuration: {path}'
    write(old,job)
    done=path/'complete.json'
    if not done.exists():
        # Incomplete process state cannot be mixed into a resumed formal group.
        if (path/'worker.log').exists():
            archive=path.parent/(path.name+f'.interrupted-{time.time_ns()}');path.rename(archive);path.mkdir();write(path/'job.json',job)
        cmd=[str(PYTHONS[system]),str(ROOT/'scripts/worker.py'),'--job',str(path/'job.json')]
        write(path/'launch_command.json',cmd)
        with (path/'worker.log').open('w') as f:
            p=subprocess.Popen(cmd,cwd=REPOS[system],env=environment(),stdout=f,stderr=subprocess.STDOUT)
            status(state=phase,system=system,experiment=exp,slots=slots,budget=budget,output=output,path=str(path),pid=p.pid)
            p.wait()
        if not done.exists():write(done,dict(ok=False,status='error',error=f'Worker exit {p.returncode} without completion'))
    result=json.loads(done.read_text());mem=path/'gpu_memory_summary.json'
    result.update(peak_bytes=json.loads(mem.read_text())['peak_bytes'] if mem.exists() else None,path=str(path),slots=slots)
    return result

def calibrate(system,exp,budget,output=512):
    limit=min(budget*GIB,PHYSICAL)-GUARD
    dest=ROOT/'metadata'/f'capacity_{exp}_{system}_B{budget}.json'
    if dest.exists():return json.loads(dest.read_text())
    q=QUANTUM[system];maximum=MAXIMUM[system]
    # Low-capacity empirical anchor isolates non-cache overhead at the actual context.
    first=416 if system=='CACHED' else 64 if system=='MoE-SpAc' else 0
    requests=[json.loads((ROOT/'metadata/length_requests.json').read_text())[0]['request_id']] if exp=='length' else ['81','133']
    observations=[];overhead=0;slots=first;seen=set()
    for attempt in range(16):
        calpath=f'calibration/{exp}/{system}/B{budget}/slots_{slots}'
        previous=ROOT/calpath/'job.json'
        selected=json.loads(previous.read_text())['requests'] if previous.exists() else requests
        r=run(system,exp,slots,budget,output,'calibration',calpath,selected)
        observations.append(r);seen.add(slots)
        write(dest.with_suffix('.observations.json'),observations)
        if not r['ok']:
            if r.get('status')!='cuda_oom':raise RuntimeError(f'Calibration error (not OOM): {r["path"]}')
            if slots==0 or (system=='CACHED' and slots<=q):
                conf=dict(status='oom',oom_kind='cuda_oom',slots=slots,evidence=observations);write(dest,conf);return conf
            maximum=min(maximum,slots-q)
            slots=max(q,(slots//q//2)*q)
            if system=='MoE-SpAc' and slots<64:slots=0
            continue
        overhead=max(overhead,r['peak_bytes']-slots*EXPERT_BYTES)
        candidate=min(maximum,q*math.floor((limit-overhead)/(q*EXPERT_BYTES)))
        if system=='KTransformers':candidate=0
        if candidate<(64 if system=='MoE-SpAc' else q) and system!='KTransformers':
            # A zero-slot GGUF is also attempted as direct capacity-floor evidence.
            zero=None
            if system=='MoE-SpAc':
                try:zero=run(system,exp,0,budget,output,'capacity_floor',f'calibration/{exp}/{system}/B{budget}/zero_slots',['81'] if exp=='hbm' else [json.loads((ROOT/'metadata/length_requests.json').read_text())[0]['request_id']])
                except Exception as e:zero=dict(status='unsupported_zero_capacity',error=str(e))
            if zero and zero.get('ok') and zero['peak_bytes']<=limit:
                conf=dict(status='ok',slots=0,ratio=0,peak_bytes=zero['peak_bytes'],guard_bytes=GUARD,evidence=observations,zero_capacity_attempt=zero);write(dest,conf);return conf
            if zero and not zero.get('ok'):raise RuntimeError(f'Zero-cache capacity floor failed: {zero}')
            conf=dict(status='oom',oom_kind='budget_infeasible',slots=0,ratio=0,non_cache_lower_bound_bytes=zero['peak_bytes'] if zero and zero.get('ok') else overhead,positive_cache_noncache_estimate_bytes=overhead,limit_with_guard_bytes=limit,evidence=observations,zero_capacity_attempt=zero,capacity_floor_method='actual zero-cache measured peak when available; positive-cache minus tensor bytes retained separately as an overhead estimate')
            write(dest,conf);return conf
        if r['peak_bytes']<=limit and slots==candidate:
            conf=dict(status='ok',slots=slots,ratio=slots/1664,peak_bytes=r['peak_bytes'],non_cache_bytes=overhead,limit_with_guard_bytes=limit,guard_bytes=GUARD,default_maximum=maximum,granularity=q,formula='min(default maximum, floor_q((budget - measured noncache - 256 MiB)/expert_bytes))',evidence=observations)
            write(dest,conf);return conf
        if candidate in seen:
            safe=[x for x in observations if x['ok'] and x['peak_bytes']<=limit and x['slots']<=candidate]
            if safe:
                best=max(safe,key=lambda x:x['slots']);candidate=best['slots']
                conf=dict(status='ok',slots=candidate,ratio=candidate/1664,peak_bytes=best['peak_bytes'],non_cache_bytes=overhead,guard_bytes=GUARD,evidence=observations,formula='largest observed legal capacity under worst measured noncache plus guard')
                write(dest,conf);return conf
            candidate=max(q,candidate-q)
        slots=candidate
    raise RuntimeError(f'Capacity did not converge: {dest}')

def formal(system,exp,budget,output,conf):
    key=f'{exp}/{system}/'+(f'B{budget}' if exp=='hbm' else f'N{output}')
    accepted=ROOT/'accepted'/f'{key}.json'
    if accepted.exists():return
    if conf['status']!='ok':
        write(accepted,dict(system=system,experiment=exp,budget=budget,output=output,**conf));return
    slots=conf['slots'];q=QUANTUM[system]
    for retry in range(12):
        r=run(system,exp,slots,budget,output,'formal',f'main/{key}/attempt_{retry}_slots_{slots}')
        limit=min(budget*GIB,PHYSICAL)
        if r['ok'] and r['peak_bytes']<=limit:
            write(accepted,dict(system=system,experiment=exp,budget=budget,output=output,status='ok',**r));announce(f'Completed {key}: slots={slots}, peak={r["peak_bytes"]/GIB:.3f} GiB');return
        write(Path(r['path'])/'rejected.json',dict(reason='over_budget' if r['ok'] else r.get('status'),limit_bytes=limit))
        if not r['ok'] and r.get('status')!='cuda_oom':raise RuntimeError(f'Formal error: {r["path"]}')
        if exp=='length':raise RuntimeError(f'Frozen length capacity exceeded or OOM: recalibrate and rerun every length: {r["path"]}')
        excess=max(0,(r['peak_bytes'] or limit)-limit)+GUARD
        slots-=max(q,q*math.ceil(excess/(q*EXPERT_BYTES)))
        if system=='MoE-SpAc' and 0<slots<64:slots=0
        if slots<0 or (system=='CACHED' and slots<q):
            write(accepted,dict(system=system,experiment=exp,budget=budget,output=output,status='oom',oom_kind='budget_infeasible_after_formal',evidence=r));return
    raise RuntimeError(f'Formal group capacity did not converge: {key}')

def main():
    shared_lock=Path('/home/linke/deepseek_budget_length_20260919/runner.lock').open('a');fcntl.flock(shared_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    lock=(ROOT/'runner.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    # Lock is shared with any manual validation launches in this experiment.
    used=int(subprocess.check_output(['nvidia-smi','-i','1','--query-gpu=memory.used','--format=csv,noheader,nounits']).decode().strip())
    assert used<100,f'GPU 1 not idle: {used} MiB'
    assert (ROOT/'metadata/prepared.json').exists()
    failures=[]
    for system in ['MoE-SpAc']:
        try:
            short=run(system,'hbm',416 if system=='CACHED' else 64 if system=='MoE-SpAc' else 0,24,32,'validation',f'validation/{system}/short_v2',['81'])
            if not short['ok']:raise RuntimeError(f'Short validation failed: {short["path"]}')
            # Calibrate at 8192 on the first original request; validate long context separately.
            longconf=calibrate(system,'length',24,8192)
            if longconf['status']=='ok':
                probe=run(system,'length',longconf['slots'],24,32,'validation',f'validation/{system}/long_context',probe=True)
                if not probe['ok']:raise RuntimeError(f'Long context validation failed: {probe["path"]}')
                if probe['peak_bytes']>PHYSICAL-GUARD:raise RuntimeError(f'Long-context validation exceeds safe physical capacity: {probe["path"]}')
            for n in LENGTHS:formal(system,'length',24,n,longconf)
            if system=='KTransformers':
                conf=calibrate(system,'hbm',24)
                formal(system,'hbm',24,512,conf)
            else:
                for b in BUDGETS:formal(system,'hbm',b,512,calibrate(system,'hbm',b))
        except Exception as e:
            failures.append(dict(system=system,error=str(e)));announce(f'ERROR {system}: {e}');write(ROOT/'failures.json',failures)
        subprocess.run([str(PYTHONS['KTransformers']),str(ROOT/'scripts/report.py')],check=True)
    write(ROOT/'failures.json',failures)
    if not failures:
        subprocess.run([sys.executable,str(ROOT/'scripts/audit.py')],check=True)
    status(state='complete' if not failures else 'needs_inspection',failures=failures)
if __name__=='__main__':main()
