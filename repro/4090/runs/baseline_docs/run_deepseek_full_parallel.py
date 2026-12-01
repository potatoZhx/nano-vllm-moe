#!/usr/bin/env python3
"""Persistent coordinator: three baseline suites in parallel with NUMA isolation."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from compare_deepseek_parallel import RESOURCES, write_json
ROOT = Path(__file__).resolve().parent

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output-dir',type=Path,required=True)
    args=p.parse_args()
    root=args.output_dir.resolve()
    root.mkdir(parents=True,exist_ok=True)
    if (root/'coordinator.json').exists():
        raise SystemExit('Refusing to overwrite an existing run')
    procs={}; jobs={}
    for name,r in RESOURCES.items():
        env=os.environ.copy()
        env.update(DEEPSEEK_BASELINE=name,DEEPSEEK_INFINITY_OFFLOAD=str(root/'moe_infinity_offload'),
                   CUDA_VISIBLE_DEVICES=str(r['gpu']),PYTHONUNBUFFERED='1')
        for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']:
            env[key]='16'
        cmd=[sys.executable,str(ROOT/f'run_{name}_deepseek_v2_lite_tpot_suite.py'),
             '--benchmark-script',str(ROOT/'bench_deepseek_bound.py'),
             '--datasets','mt_bench,humaneval,mmlu_pro','--mmlu-split','validation',
             '--limit','-1','--max-new-tokens','512','--max-context-length','4096',
             '--no-sample','--no-chat-template','--cpu-infer-threads','16',
             '--cpu-affinity',r['cpus'],'--cuda-visible-devices',str(r['gpu']),
             '--output-dir',str(root/name)]
        with (root/f'{name}.log').open('w') as log:
            proc=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,env=env)
        procs[name]=proc
        jobs[name]=dict(pid=proc.pid,command=cmd,resource=r,status='running')
    while True:
        for name,proc in procs.items():
            code=proc.poll()
            jobs[name].update(status='running' if code is None else ('completed' if code==0 else 'failed'),return_code=code)
        running=any(j['status']=='running' for j in jobs.values())
        status='running' if running else ('completed' if all(j['status']=='completed' for j in jobs.values()) else 'completed_with_failures')
        write_json(root/'coordinator.json',dict(pid=os.getpid(),updated_unix=time.time(),status=status,jobs=jobs))
        if not running:break
        time.sleep(15)
    return 0 if status=='completed' else 1

if __name__=='__main__':raise SystemExit(main())
