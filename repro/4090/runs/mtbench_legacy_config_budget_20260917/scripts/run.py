import fcntl,math,subprocess,time
from common import *
GIB=2**30;GUARD=256*2**20;ANCHORS={'CACHED':2016,'MoE-SpAc':1106}
def announce(x):print(time.strftime('%Y-%m-%d %H:%M:%S'),x,flush=True)
def status(**kw):write(ROOT/'status.json',dict(updated_at=time.time(),**kw))
def physical():
    mib=int(subprocess.check_output(['nvidia-smi','-i','1','--query-gpu=memory.total','--format=csv,noheader,nounits']).decode().strip())
    return mib*2**20
PHYSICAL=physical()
def make_gguf(slots):
    path=ROOT/'models'/f'slots_{slots}.gguf';status(state='preparing_gguf',slots=slots)
    with (ROOT/'gguf.log').open('a') as f:
        subprocess.run([str(PYTHONS['MoE-SpAc']),str(ROOT/'scripts/gguf_capacity.py'),'--slots',str(slots),'--out',str(path)],stdout=f,stderr=subprocess.STDOUT,check=True)
    return path

def run(system,budget,total_slots,out,requests='81,133'):
    done=out/'complete.json'
    if done.exists():
        if not json.loads(done.read_text())['ok']:raise RuntimeError(f'Recorded failure: {out}; inspect before adjusting')
        return json.loads((out/'gpu_memory_summary.json').read_text())['peak_bytes']
    if requests=='all' and list(out.glob('*/result.json')):raise RuntimeError(f'Partial formal group: {out}')
    model=make_gguf(total_slots) if system=='MoE-SpAc' else None
    slots=total_slots//48 if system=='CACHED' else total_slots
    out.mkdir(parents=True,exist_ok=True)
    cmd=[str(PYTHONS[system]),str(ROOT/'scripts/worker.py'),'--system',system,'--hbm',str(budget),'--slots',str(slots),'--util','.99','--out',str(out),'--requests',requests]
    if model:cmd+=['--gguf',str(model)]
    write(out/'launch_command.json',cmd);announce(f'Start {system} B{budget} slots={total_slots} {out.relative_to(ROOT)}')
    with (out/'worker.log').open('w') as f:
        p=subprocess.Popen(cmd,cwd=REPOS[system],env=environment(),stdout=f,stderr=subprocess.STDOUT)
        status(state='running' if requests=='all' else 'calibrating',system=system,budget=budget,pid=p.pid,out=str(out))
        while p.poll() is None:time.sleep(3)
    if p.returncode or not done.exists() or not json.loads(done.read_text())['ok']:raise RuntimeError(f'Worker failed: {out}; inspect measured memory before ratio change')
    peak=json.loads((out/'gpu_memory_summary.json').read_text())['peak_bytes']
    announce(f'End {system} B{budget}: peak {peak/GIB:.3f} GiB')
    return peak

def calibrate(system):
    dest=ROOT/'metadata'/f'calibrated_{system}.json'
    if dest.exists():return json.loads(dest.read_text())
    anchor=ANCHORS[system];q=48 if system=='CACHED' else 1
    out=ROOT/'calibration'/system/'B24/anchor'
    peak=run(system,24,anchor,out)
    if peak>min(24*GIB,PHYSICAL)-GUARD:raise RuntimeError(f'{system} anchor lacks runtime headroom; recalculate from {out}')
    overhead=peak-anchor*EXPERT_BYTES
    records=[dict(budget=24,slots=anchor,peak_bytes=peak,overhead_bytes=overhead,path=str(out))]
    for iteration in range(1,7):
        table={str(b):int(q*math.floor((anchor/q)*(b*GIB-overhead-GUARD)/(24*GIB-overhead-GUARD))) for b in BUDGETS}
        table['24']=anchor
        assert len(set(table.values()))==5 and list(table.values())==sorted(table.values())
        assert table['12']>=384 if system=='CACHED' else table['12']>=128
        old_overhead=overhead;confs={}
        for b in BUDGETS:
            slots=table[str(b)]
            match=next((r for r in records if r['budget']==b and r['slots']==slots),None)
            if match is None:
                d=ROOT/'calibration'/system/f'B{b}'/f'slots_{slots}'
                pk=run(system,b,slots,d)
                match=dict(budget=b,slots=slots,peak_bytes=pk,overhead_bytes=pk-slots*EXPERT_BYTES,path=str(d));records.append(match)
            overhead=max(overhead,match['overhead_bytes'])
            confs[str(b)]=dict(total_cache_slots=slots,ratio=slots/6144,expert_cache_bytes=slots*EXPERT_BYTES,
                calibration_peak_bytes=match['peak_bytes'],calibration_path=match['path'],physical_memory_bytes=PHYSICAL)
        nexttable={str(b):int(q*math.floor((anchor/q)*(b*GIB-overhead-GUARD)/(24*GIB-overhead-GUARD))) for b in BUDGETS};nexttable['24']=anchor
        safe=all(confs[str(b)]['calibration_peak_bytes']<=min(b*GIB,PHYSICAL)-GUARD for b in BUDGETS)
        write(ROOT/'metadata'/f'capacity_calculation_{system}.json',dict(iteration=iteration,anchor_slots=anchor,expert_bytes=EXPERT_BYTES,
            guard_bytes=GUARD,physical_memory_bytes=PHYSICAL,maximum_non_cache_bytes=overhead,previous_non_cache_bytes=old_overhead,
            table=table,next_table=nexttable,observations=records,formula='floor_q(anchor * (B - O - G) / (24 GiB - O - G))'))
        if nexttable==table and safe:
            write(dest,confs);return confs
        if nexttable==table and not safe:raise RuntimeError('Capacity mapping cannot meet measured memory limits without changing anchor')
    raise RuntimeError('Capacity calibration did not converge; inspect recorded overhead')

def main():
    lock=(ROOT/'runner.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    try:
        configs={s:calibrate(s) for s in ['CACHED','MoE-SpAc']}
        write(ROOT/'metadata/final_config.json',dict(systems=configs,frozen_at=time.time(),physical_memory_bytes=PHYSICAL))
        for system in ['CACHED','MoE-SpAc']:
            for b in BUDGETS:
                conf=configs[system][str(b)]
                peak=run(system,b,conf['total_cache_slots'],ROOT/'main'/system/f'B{b}',requests='all')
                subprocess.run([sys.executable,str(ROOT/'scripts/report.py')],check=True)
                if peak>min(b*GIB,PHYSICAL):raise RuntimeError(f'Formal {system} B{b} exceeded memory budget; preserve group and inspect')
        subprocess.run([sys.executable,str(ROOT/'scripts/audit.py')],check=True)
        subprocess.run([str(PYTHONS['CACHED']),str(ROOT/'scripts/plot.py')],check=True)
        status(state='complete',finished_at=time.time())
    except Exception as e:status(state='needs_inspection',error=str(e));raise
if __name__=='__main__':main()
