import argparse
import fcntl
import json
import math
import os
import shlex
import subprocess
import sys
import time
from common import *

def announce(message):
    print(time.strftime('%Y-%m-%d %H:%M:%S'), message, flush=True)

def run_one(system,request,budget,phase,slots):
    directory=ROOT/phase/system/f'L{budget}'/request
    directory.mkdir(parents=True,exist_ok=True)
    final=directory/'result.json'
    if final.exists():
        row=json.loads(final.read_text())
        if row.get('status')=='ok' and (system!='CACHED' or row['slots_per_layer']==slots):
            announce(f'Resume: {system} {request} L{budget} already complete')
            return row,None
    attempt=directory/f'attempt_{len(list(directory.glob("attempt_*")))+1:03d}'
    attempt.mkdir()
    command=[str(PYTHONS[system]),str(ROOT/'scripts/worker.py'),'--system',system,'--request',request,
             '--budget',str(budget),'--out',str(attempt),'--slots',str(slots),'--phase',phase]
    (attempt/'command.txt').write_text(shlex.join(command)+'\n')
    announce(f'Start {phase} {system} {request} L{budget} slots={slots}')
    with (attempt/'worker.log').open('w') as logfile, (attempt/'gpu_memory.jsonl').open('w') as memlog:
        process=subprocess.Popen(command,cwd=REPOS[system],env=environment(),stdout=logfile,stderr=subprocess.STDOUT)
        write(ROOT/'status.json',dict(state='running',phase=phase,system=system,request=request,budget=budget,
              slots=slots,pid=process.pid,attempt=str(attempt),started_at=time.time()))
        while process.poll() is None:
            try:
                usage=subprocess.check_output(['nvidia-smi','-i','1','--query-gpu=memory.used,memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True).strip()
                memlog.write(json.dumps(dict(timestamp=time.time(),usage=usage))+'\n')
                memlog.flush()
            except Exception:
                pass
            time.sleep(5)
    result=attempt/'result.json'
    if result.exists():
        row=json.loads(result.read_text())
    else:
        row=dict(system=system,request_id=request,max_new_tokens=budget,phase=phase,status='error',
                 error=f'worker exited {process.returncode} without structured result',raw_output_path=str(attempt))
        write(result,row)
    row['process_returncode']=process.returncode
    if row.get('status')=='ok' and process.returncode:
        row.update(status='error',error=f'engine shutdown failed with exit {process.returncode}')
    write(final,row)
    announce(f'End {system} {request} L{budget}: {row["status"]}, N={row.get("generated_tokens")}, TPOT={row.get("tpot_ms")}')
    return row,attempt

def capacity_candidate(slots,attempt):
    path=attempt/'capacity.json'
    if not path.exists():
        return None
    cap=json.loads(path.read_text())
    if cap['available_blocks']>=cap['required_blocks']:
        return None
    candidates=json.loads((ROOT/'metadata/slot_candidates.json').read_text())
    missing=cap['required_blocks']-cap['available_blocks']
    # Include one allocation block of headroom, not a fixed expert-ratio decrement.
    need=(missing+1)*cap['block_bytes']
    previous=candidates[str(slots)]['weight_bytes']
    feasible=[int(k) for k,v in candidates.items() if int(k)<slots and v['weight_bytes']<=previous-need]
    if not feasible:
        return None
    selected=max(feasible)
    explanation=dict(reason='KV capacity shortfall',observed=cap,missing_blocks=missing,
                     block_rounding_guard_bytes=cap['block_bytes'],required_weight_release_bytes=need,
                     previous_slots=slots,selected_slots=selected,selected=candidates[str(selected)],
                     policy='largest candidate fitting observed capacity deficit plus one KV block guard')
    write(attempt/'ratio_calculation.json',explanation)
    announce(f'Theoretical KV budget adjustment: {slots} -> {selected} slots/layer; release at least {need/2**20:.1f} MiB')
    return selected

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--phase',choices=['smoke','main'],required=True)
    p.add_argument('--system',choices=list(REPOS))
    p.add_argument('--slots',type=int)
    args=p.parse_args()
    lock=(ROOT/'runner.lock').open('w')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    state_path=ROOT/'metadata/run_state.json'
    state=json.loads(state_path.read_text()) if state_path.exists() else dict(slots=42)
    if args.slots is not None:
        state['slots']=args.slots
    write(state_path,state)
    systems=[args.system] if args.system else list(REPOS)
    if args.phase=='smoke':
        jobs=[(s,r,b) for s in systems for r,b in [('lbw_en_0057',32),('smoke_eos',256)]]
    else:
        requests=[r['request_id'] for r in json.loads((ROOT/'metadata/requests.json').read_text()) if r['request_id'].startswith('lbw_')]
        jobs=[(s,r,b) for b in [8192,1024,2048,4096] for s in systems for r in requests]
    for system,request,budget in jobs:
        while True:
            row,attempt=run_one(system,request,budget,args.phase,state['slots'])
            if row['status']=='ok':
                break
            candidate=capacity_candidate(state['slots'],attempt) if system=='CACHED' and attempt else None
            if candidate is not None and args.phase=='smoke':
                state['slots']=candidate
                write(state_path,state)
                continue
            write(ROOT/'status.json',dict(state='needs_inspection',result=row,attempt=str(attempt)))
            return 1
    write(ROOT/'status.json',dict(state=args.phase+'_complete',slots=state['slots'],finished_at=time.time()))
    return 0

if __name__=='__main__':
    sys.exit(main())
