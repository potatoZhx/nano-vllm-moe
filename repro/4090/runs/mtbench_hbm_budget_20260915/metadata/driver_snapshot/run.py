import argparse,fcntl,math,subprocess,time
from common import *
GiB=2**30;MiB=2**20;EXPERT=9*MiB;LAYER=48*EXPERT;BLOCK=24*MiB

def announce(x):print(time.strftime('%Y-%m-%d %H:%M:%S'),x,flush=True)
def status(**kw):write(ROOT/'status.json',dict(updated_at=time.time(),**kw))
def run(system,hbm,slots,util,out,requests='81,133',gguf=None):
    complete=out/'complete.json'
    if complete.exists() and json.loads(complete.read_text()).get('ok'):
        return json.loads((out/'gpu_memory_summary.json').read_text())['peak_bytes']
    if requests=='all' and list(out.glob('*/result.json')):
        raise RuntimeError(f'Partial formal group requires inspection before resume: {out}')
    out.mkdir(parents=True,exist_ok=True)
    cmd=[str(PYTHONS[system]),str(ROOT/'scripts/worker.py'),'--system',system,'--hbm',str(hbm),'--slots',str(slots),
         '--util',str(util),'--out',str(out),'--requests',requests]
    if gguf:cmd+=['--gguf',str(gguf)]
    write(out/'launch_command.json',cmd);announce(f'Start {system} B{hbm} slots={slots} {out.relative_to(ROOT)}')
    with (out/'worker.log').open('w') as f:
        p=subprocess.Popen(cmd,cwd=REPOS[system],env=environment(),stdout=f,stderr=subprocess.STDOUT)
        status(state='running' if requests=='all' else 'calibrating',system=system,hbm_budget_gib=hbm,pid=p.pid,out=str(out))
        while p.poll() is None:time.sleep(3)
    if p.returncode or not complete.exists() or not json.loads(complete.read_text()).get('ok'):
        raise RuntimeError(f'Worker failed: {out}; inspect logs before changing any ratio')
    peak=json.loads((out/'gpu_memory_summary.json').read_text())['peak_bytes']
    announce(f'End {system} B{hbm}: peak={peak/GiB:.3f} GiB')
    return peak

def cached_calibrate():
    cfgpath=ROOT/'metadata/calibrated_cached.json'
    configs=json.loads(cfgpath.read_text()) if cfgpath.exists() else {}
    for budget in [12,15,18,21]:
        if str(budget) in configs:continue
        base=ROOT/'calibration/CACHED'/f'B{budget}'
        if budget==12:slots,util=16,.5
        else:
            prev=configs[str(budget-3)];slots=prev['slots']+7
            util=prev['util']+7*LAYER/prev['device_total_bytes']
        for attempt in range(1,7):
            out=base/f'attempt_{attempt:03d}'
            # Resume the exact candidate which produced this result.
            if (out/'job.json').exists():
                job=json.loads((out/'job.json').read_text());slots,util=job['slots'],job['util']
            try:
                if (out/'complete.json').exists() and not json.loads((out/'complete.json').read_text()).get('ok'):
                    raise RuntimeError('Previously recorded calibration failure')
                peak=run('CACHED',budget,slots,util,out)
            except RuntimeError:
                if not (out/'capacity.json').exists():raise
                cap=json.loads((out/'capacity.json').read_text())
                if cap['available_blocks']>=4:raise
                release=(4-cap['available_blocks']+.25)*BLOCK
                nextutil=util+release/cap['total_bytes']
                write(out/'next_candidate_calculation.json',dict(reason='measured KV shortfall; expert slots unchanged',
                    observed_blocks=cap['available_blocks'],required_blocks=4,added_allocation_budget_bytes=release,
                    previous_util=util,selected_util=nextutil,selected_slots=slots))
                util=nextutil
                continue
            cap=json.loads((out/'capacity.json').read_text());blocks=cap['available_blocks'];total=cap['total_bytes']
            overhead=peak-slots*LAYER-blocks*BLOCK
            target_blocks=blocks if 4<=blocks<=8 else 6
            candidate=math.floor((budget*GiB-128*MiB-overhead-target_blocks*BLOCK)/LAYER)
            assert 8<=candidate<=48
            # The 0.25 block offset stays inside the desired integer KV bin.
            nextutil=util+((candidate-slots)*LAYER-(blocks-target_blocks)*BLOCK+(0.25*BLOCK if blocks!=target_blocks else 0))/total
            calc=dict(budget_gib=budget,peak_bytes=peak,observed_blocks=blocks,observed_slots=slots,non_cache_overhead_bytes=overhead,
                guard_bytes=128*MiB,desired_kv_blocks=target_blocks,selected_slots=candidate,selected_util=nextutil,
                formula='floor((budget - measured non-cache overhead - 128 MiB guard - actual bounded KV blocks) / (48*9 MiB))')
            write(out/'next_candidate_calculation.json',calc)
            if candidate==slots and 4<=blocks<=8 and peak<=budget*GiB:
                configs[str(budget)]=dict(slots=slots,util=util,ratio=slots/128,cache_slots=slots*48,cache_bytes=slots*LAYER,
                    calibrated_peak_bytes=peak,device_total_bytes=total,kv_blocks=blocks,calibration_path=str(out))
                write(cfgpath,configs);break
            slots,util=candidate,nextutil
        else:raise RuntimeError(f'CACHED B{budget} calibration did not converge')
    return configs

def gguf(slots,budget):
    model=ROOT/'models'/f'B{budget}.gguf'
    status(state='preparing_gguf',hbm_budget_gib=budget,slots=slots)
    with (ROOT/f'gguf_B{budget}.log').open('a') as f:
        subprocess.run([str(PYTHONS['MoE-SpAc']),str(ROOT/'scripts/gguf_capacity.py'),'--slots',str(slots),'--out',str(model)],stdout=f,stderr=subprocess.STDOUT,check=True)
    return model

def spac_calibrate(cached):
    cfgpath=ROOT/'metadata/calibrated_spac.json';configs=json.loads(cfgpath.read_text()) if cfgpath.exists() else {}
    for budget in [12,15,18,21]:
        if str(budget) in configs:continue
        if budget==12:slots=384
        else:
            prev=configs[str(budget-3)]
            slots=math.floor((cached[str(budget)]['calibrated_peak_bytes']-64*MiB-prev['non_cache_overhead_bytes'])/EXPERT)
        for attempt in range(1,5):
            out=ROOT/'calibration/MoE-SpAc'/f'B{budget}'/f'attempt_{attempt:03d}'
            if (out/'job.json').exists():slots=json.loads((out/'job.json').read_text())['slots']
            model=gguf(slots,budget)
            peak=run('MoE-SpAc',budget,slots,0,out,gguf=model)
            overhead=peak-slots*EXPERT;target=cached[str(budget)]['calibrated_peak_bytes']-64*MiB
            candidate=math.floor((target-overhead)/EXPERT);assert 128<=candidate<=6144
            write(out/'next_candidate_calculation.json',dict(budget_gib=budget,cached_peak_bytes=cached[str(budget)]['calibrated_peak_bytes'],
                pair_margin_bytes=64*MiB,spac_peak_bytes=peak,non_cache_overhead_bytes=overhead,selected_slots=candidate,
                formula='floor((paired CACHED peak - 64 MiB - measured non-cache overhead) / 9 MiB)'))
            if peak<=budget*GiB and abs(peak-target)<=48*MiB:
                configs[str(budget)]=dict(slots=slots,ratio=slots/6144,cache_bytes=slots*EXPERT,model=str(model),
                    calibrated_peak_bytes=peak,non_cache_overhead_bytes=overhead,calibration_path=str(out))
                write(cfgpath,configs);break
            slots=candidate
        else:raise RuntimeError(f'MoE-SpAc B{budget} calibration did not converge')
    return configs

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--phase',choices=['cached_calibration','all'],default='all');a=parser.parse_args()
    lock=(ROOT/'runner.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    try:
        c=cached_calibrate()
        if a.phase=='cached_calibration':status(state='cached_calibration_complete');return
        s=spac_calibrate(c)
        write(ROOT/'metadata/final_budget_config.json',dict(CACHED=c,MoE_SpAc=s,KTransformers='native CPU-experts; measured once',frozen_at=time.time()))
        for budget in [12,15,18,21]:
            for system,conf in [('CACHED',c[str(budget)]),('MoE-SpAc',s[str(budget)])]:
                out=ROOT/'main'/system/f'B{budget}'
                peak=run(system,budget,conf['slots'],conf.get('util',0),out,requests='all',gguf=conf.get('model'))
                subprocess.run([sys.executable,str(ROOT/'scripts/report.py')],check=True)
                if peak>budget*GiB:
                    raise RuntimeError(f'Formal sampled peak exceeded B{budget}: {peak/GiB:.3f} GiB; preserve results and inspect, no blind retry')
        run('KTransformers',0,0,0,ROOT/'main/KTransformers/native',requests='all')
        subprocess.run([sys.executable,str(ROOT/'scripts/report.py')],check=True)
        subprocess.run([sys.executable,str(ROOT/'scripts/audit.py')],check=True)
        subprocess.run([str(PYTHONS['MoE-SpAc']),str(ROOT/'scripts/plot.py')],check=True)
        status(state='complete',finished_at=time.time())
    except Exception as e:
        status(state='needs_inspection',error=str(e));raise

if __name__=='__main__':main()
