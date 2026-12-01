"""Independent-process ABBA, followed by a separate diagnostic Nsight capture."""
from pathlib import Path
import hashlib
import json
import os
import subprocess
import sys
import time

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
OUT=ROOT/'results/overhead_critical_path_20260921/complete'


def save(path,obj):
    path.write_text(json.dumps(obj,indent=2)+'\n')


def main():
    OUT.mkdir(parents=True,exist_ok=False)
    sequence=['0_control','1_events','2_events','3_control','4_nsys']
    sources={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [HERE/'run.py',HERE/'trace_runtime.py']}
    save(OUT/'plan.json',dict(sequence=sequence,samples=8,output_tokens=512,gpu=2,cpus='64-96',
        seed=42,measurement_script_hashes=sources,created_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
        protocol='Independent-process ABBA; CUDA stream markers; common boundary drain outside decode; separate diagnostic Nsight run'))
    env={k:v for k,v in os.environ.items() if not k.startswith('NANOVLLM_')}
    env.update(CUDA_VISIBLE_DEVICES='2',PYTHONUNBUFFERED='1')
    for case in sequence:
        assert all(hashlib.sha256((HERE/p).read_bytes()).hexdigest()==h for p,h in sources.items())
        guard=subprocess.run([sys.executable,str(ROOT/'scripts/exp_resource_guard.py'),'--gpu','2','--cpus','64-96','--min-cpu-count','16'],capture_output=True,text=True)
        save(OUT/f'{case}.guard.json',dict(returncode=guard.returncode,stdout=guard.stdout,stderr=guard.stderr))
        if guard.returncode:raise RuntimeError(guard.stdout+guard.stderr)
        mode=case.split('_',1)[1]
        command=['taskset','-c','64-96',sys.executable,'-u',str(HERE/'run.py'),'--mode',mode,
            '--samples','2' if mode=='nsys' else '8','--output-tokens','128' if mode=='nsys' else '512',
            '--output',str(OUT/case)]
        if mode=='nsys':
            command=['nsys','profile','--trace=cuda,nvtx','--sample=none','--cpuctxsw=none',
                '--cuda-graph-trace=graph:host-only','--cuda-event-trace=false',
                '--capture-range=cudaProfilerApi','--capture-range-end=stop',
                '--output='+str(OUT/'diagnostic')]+command
        save(OUT/f'{case}.command.json',dict(argv=command,cuda_visible_devices='2'))
        with (OUT/f'{case}.log').open('w') as log:
            process=subprocess.Popen(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
            save(OUT/'status.json',dict(state='running',case=case,pid=process.pid))
            print('Starting',case,flush=True)
            code=process.wait()
        if code:
            save(OUT/'status.json',dict(state='failed',case=case,returncode=code))
            raise RuntimeError(f'{case} failed: {code}')
        print('Completed',case,flush=True)
    with (OUT/'nsys_export.log').open('w') as log:
        subprocess.run(['nsys','export','--type=sqlite','--output='+str(OUT/'diagnostic.sqlite'),str(OUT/'diagnostic.nsys-rep')],stdout=log,stderr=subprocess.STDOUT,check=True)
    save(OUT/'status.json',dict(state='complete',cases=sequence))


if __name__=='__main__':main()
