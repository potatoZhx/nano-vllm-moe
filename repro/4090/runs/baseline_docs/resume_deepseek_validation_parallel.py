#!/usr/bin/env python3
"""Resume the existing run, preserving completed data and selecting validation/70."""
import concurrent.futures
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from compare_deepseek_parallel import RESOURCES,write_json
from run_baseline_tpot_suite_common import BASELINES,refresh_aggregate
from bench_tpot_common import summarize_dataset,write_csv,write_jsonl
ROOT=Path(__file__).resolve().parent
OUT=Path(sys.argv[1]).resolve()
EXPECTED={'mt_bench':80,'humaneval':164,'mmlu_pro':70}

def rows(path):
    if not path.exists():return []
    result=[]
    for x in path.read_text().splitlines():
        try:
            if x.strip():result.append(json.loads(x))
        except json.JSONDecodeError:pass
    return result

def alive(pid):
    try:return Path(f'/proc/{pid}/stat').read_text().split()[2]!='Z'
    except FileNotFoundError:return False

def worker(name):
    r=RESOURCES[name];folder=OUT/name
    if name=='mixtral_offloading':
        while alive(1027344):time.sleep(5)
    for dataset in ['mt_bench','mmlu_pro','humaneval']:
        dest=folder/'datasets'/dataset
        existing=rows(dest/'results.jsonl')
        if len(existing)==EXPECTED[dataset]:
            write_csv(dest/'summary.csv',[summarize_dataset(dataset,existing)])
            continue
        offset=len(existing)
        target=dest if offset==0 else folder/'recovery_chunks'/dataset
        target.mkdir(parents=True,exist_ok=True)
        env=os.environ.copy()
        env.update(DEEPSEEK_BASELINE=name,DEEPSEEK_INFINITY_OFFLOAD=str(OUT/'moe_infinity_offload'),CUDA_VISIBLE_DEVICES=str(r['gpu']),PYTHONUNBUFFERED='1')
        for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']:env[key]='16'
        cmd=[str(BASELINES[name].python),str(ROOT/'bench_deepseek_bound.py'),'--dataset',dataset,
             '--mmlu-split','validation','--mmlu-jsonl',str(OUT/'mmlu_pro_validation.jsonl'),
             '--limit','-1','--offset',str(offset),'--max-new-tokens','512','--no-sample','--no-chat-template',
             '--cpu-infer-threads','16','--cpu-affinity',r['cpus'],'--cuda-visible-devices',str(r['gpu']),
             '--output-dir',str(target)]
        write_json(folder/'recovery_active.json',dict(dataset=dataset,command=cmd,status='running'))
        with (folder/'logs'/f'{dataset}_validation_recovery.log').open('w') as log:
            proc=subprocess.Popen(cmd,env=env,stdout=log,stderr=subprocess.STDOUT)
            write_json(folder/'recovery_active.json',dict(dataset=dataset,command=cmd,status='running',pid=proc.pid))
            code=proc.wait()
        if offset:
            merged=existing+rows(target/'results.jsonl')
            write_jsonl(dest/'results.jsonl',merged)
            write_csv(dest/'summary.csv',[summarize_dataset(dataset,merged)])
        write_json(folder/'recovery_active.json',dict(dataset=dataset,status='completed' if code==0 else 'failed',return_code=code))
    return name

def status():
    jobs={}
    for name in RESOURCES:
        runs=[]
        for dataset,total in EXPECTED.items():
            dest=OUT/name/'datasets'/dataset
            data=rows(dest/'results.jsonl')
            done=len(data)==total
            item=dict(dataset=dataset,status=('completed' if all(x.get('ok') for x in data) else 'completed_with_failures') if done else 'pending_or_running',n_completed=len(data),n_expected=total,result_dir=str(dest),log_path=str(OUT/name/'logs'/f'{dataset}_validation_recovery.log'))
            runs.append(item)
        jobs[name]=dict(resource=RESOURCES[name],runs=runs)
        write_json(OUT/name/'suite_status.json',dict(baseline=name,mmlu_split='validation',runs=runs,status='completed' if all(x['status']=='completed' for x in runs) else 'running_or_failed'))
        refresh_aggregate(BASELINES[name],OUT/name,list(EXPECTED),{x['dataset']:x for x in runs})
    write_json(OUT/'coordinator.json',dict(pid=os.getpid(),updated_unix=time.time(),mmlu_split='validation',jobs=jobs,status='completed' if all(x['status']=='completed' for j in jobs.values() for x in j['runs']) else 'running_or_failed'))

if __name__=='__main__':
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        fs=[pool.submit(worker,n) for n in RESOURCES]
        while not all(f.done() for f in fs):status();time.sleep(15)
        for f in fs:f.result()
    status()
