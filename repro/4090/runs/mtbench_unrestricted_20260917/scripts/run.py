import fcntl,math,subprocess,time
from common import *
MiB=2**20;GiB=2**30;EXPERT=9*MiB;LAYER=48*EXPERT;BLOCK=24*MiB
INITIAL=json.loads((ROOT/'metadata/initial_memory_calculation.json').read_text())
PHYSICAL=INITIAL['physical_memory_bytes'];GUARD=INITIAL['runtime_guard_bytes']

def announce(x):print(time.strftime('%Y-%m-%d %H:%M:%S'),x,flush=True)
def status(**kw):write(ROOT/'status.json',dict(updated_at=time.time(),**kw))
def run(system,slots,util,out,requests='81,133',gguf=None):
    complete=out/'complete.json';mem=out/'gpu_memory_summary.json'
    if complete.exists():
        if not json.loads(complete.read_text()).get('ok'):raise RuntimeError(f'Recorded failure needs inspection: {out}')
        if mem.exists():return json.loads(mem.read_text())['peak_bytes']
    if requests=='all' and list(out.glob('*/result.json')):raise RuntimeError(f'Partial formal group requires inspection: {out}')
    out.mkdir(parents=True,exist_ok=True)
    cmd=[str(PYTHONS[system]),str(ROOT/'scripts/worker.py'),'--system',system,'--slots',str(slots),'--util',str(util),'--out',str(out),'--requests',requests]
    if gguf:cmd+=['--gguf',str(gguf)]
    write(out/'launch_command.json',cmd);announce(f'Start {system} slots={slots} {out.relative_to(ROOT)}')
    with (out/'worker.log').open('w') as f:
        p=subprocess.Popen(cmd,cwd=REPOS[system],env=environment(),stdout=f,stderr=subprocess.STDOUT)
        status(state='running' if requests=='all' else 'calibrating',system=system,pid=p.pid,out=str(out))
        while p.poll() is None:time.sleep(3)
    if p.returncode or not complete.exists() or not json.loads(complete.read_text()).get('ok'):
        raise RuntimeError(f'Worker failed: {out}; inspect measured memory before adjusting expert ratio')
    peak=json.loads(mem.read_text())['peak_bytes'];announce(f'End {system}: sampled peak {peak/GiB:.3f} GiB')
    return peak

def calibrate_cached():
    cfg=ROOT/'metadata/calibrated_cached.json'
    if cfg.exists():return json.loads(cfg.read_text())
    slots=INITIAL['CACHED']['slots'];util=INITIAL['CACHED']['util']
    for i in range(1,7):
        out=ROOT/'calibration/CACHED'/f'attempt_{i:03d}'
        if (out/'job.json').exists():
            job=json.loads((out/'job.json').read_text());slots,util=job['slots'],job['util']
        try:peak=run('CACHED',slots,util,out)
        except RuntimeError:
            if not (out/'capacity.json').exists():raise
            cap=json.loads((out/'capacity.json').read_text());blocks=cap['available_blocks']
            if blocks>=4:raise
            added=(6-blocks+.25)*BLOCK
            nextutil=util+added/cap['total_bytes']
            write(out/'next_candidate_calculation.json',dict(reason='measured KV shortfall, fixed expert slots',added_budget_bytes=added,previous_util=util,next_util=nextutil))
            assert nextutil<1;util=nextutil;continue
        cap=json.loads((out/'capacity.json').read_text());blocks=cap['available_blocks'];target=blocks if 4<=blocks<=8 else 6
        overhead=peak-slots*LAYER-blocks*BLOCK
        candidate=math.floor((PHYSICAL-GUARD-overhead-target*BLOCK)/LAYER)
        nextutil=util+((candidate-slots)*LAYER-(blocks-target)*BLOCK+(.25*BLOCK if blocks!=target else 0))/cap['total_bytes']
        write(out/'next_candidate_calculation.json',dict(physical_bytes=PHYSICAL,guard_bytes=GUARD,measured_peak_bytes=peak,
            non_cache_non_kv_bytes=overhead,target_kv_blocks=target,next_slots=candidate,next_util=nextutil,
            formula='floor((physical memory - runtime guard - measured fixed overhead - KV bytes) / (48*9 MiB))'))
        if candidate==slots and 4<=blocks<=8 and peak<=PHYSICAL-GUARD:
            c=dict(slots=slots,total_cache_slots=slots*48,ratio=slots/128,util=util,kv_blocks=blocks,
                calibration_peak_bytes=peak,calibration_path=str(out),physical_memory_bytes=PHYSICAL,runtime_guard_bytes=GUARD)
            write(cfg,c);return c
        assert 8<=candidate<=48 and 0<nextutil<1
        slots,util=candidate,nextutil
    raise RuntimeError('CACHED capacity calibration did not converge')

def make_gguf(slots):
    model=ROOT/'models/unrestricted.gguf'
    status(state='preparing_gguf',slots=slots)
    with (ROOT/'gguf.log').open('a') as f:
        subprocess.run([str(PYTHONS['MoE-SpAc']),str(ROOT/'scripts/gguf_capacity.py'),'--slots',str(slots),'--out',str(model)],stdout=f,stderr=subprocess.STDOUT,check=True)
    return model

def calibrate_spac():
    cfg=ROOT/'metadata/calibrated_spac.json'
    if cfg.exists():return json.loads(cfg.read_text())
    slots=INITIAL['MoE-SpAc']['slots'];worst_overhead=0
    for i in range(1,5):
        out=ROOT/'calibration/MoE-SpAc'/f'attempt_{i:03d}'
        if (out/'job.json').exists():slots=json.loads((out/'job.json').read_text())['slots']
        model=ROOT/'models/unrestricted.gguf'
        if not (out/'complete.json').exists():model=make_gguf(slots)
        peak=run('MoE-SpAc',slots,0,out,gguf=model)
        overhead=peak-slots*EXPERT;worst_overhead=max(worst_overhead,overhead)
        candidate=math.floor((PHYSICAL-GUARD-worst_overhead)/EXPERT)
        write(out/'next_candidate_calculation.json',dict(physical_bytes=PHYSICAL,guard_bytes=GUARD,measured_peak_bytes=peak,
            non_cache_bytes=overhead,worst_observed_non_cache_bytes=worst_overhead,next_slots=candidate,formula='floor((physical memory - runtime guard - maximum observed non-cache overhead) / 9 MiB)'))
        if candidate==slots and peak<=PHYSICAL-GUARD:
            model=make_gguf(slots)
            c=dict(slots=slots,total_cache_slots=slots,ratio=slots/6144,model=str(model),calibration_peak_bytes=peak,
                calibration_path=str(out),physical_memory_bytes=PHYSICAL,runtime_guard_bytes=GUARD)
            write(cfg,c);return c
        assert 128<=candidate<=6144;slots=candidate
    raise RuntimeError('MoE-SpAc capacity calibration did not converge')

def main():
    lock=(ROOT/'runner.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    try:
        c=calibrate_cached();s=calibrate_spac()
        write(ROOT/'metadata/final_config.json',dict(CACHED=c,MoE_SpAc=s,KTransformers='reuse 20260915 native baseline; no new run',frozen_at=time.time()))
        for system,conf in [('CACHED',c),('MoE-SpAc',s)]:
            run(system,conf['slots'],conf.get('util',0),ROOT/'main'/system,requests='all',gguf=conf.get('model'))
            subprocess.run([sys.executable,str(ROOT/'scripts/report.py')],check=True)
        subprocess.run([sys.executable,str(ROOT/'scripts/audit.py')],check=True)
        status(state='complete',finished_at=time.time())
    except Exception as e:status(state='needs_inspection',error=str(e));raise

if __name__=='__main__':main()
