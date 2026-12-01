"""Fresh OFF / ON / ON / OFF processes, all on GPU2 and CPU64-96."""
import json
import os
from pathlib import Path
import subprocess
import time

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
PYTHON='/home/linke/nano-vllm-moe-unified/experiments/prefetch_pipeline/runs/20260911_0218/.venv/bin/python'


def main():
    out=HERE/'latency';out.mkdir()
    env=os.environ.copy();env['CUDA_VISIBLE_DEVICES']='2'
    commands=[]
    for index,mode in enumerate(('off','on','on','off')):
        folder=out/f'{index}_{mode}';folder.mkdir()
        cmd=['taskset','--cpu-list','64-96',PYTHON,str(HERE/'latency.py'),'--mode',mode,'--output',str(folder)]
        commands.append(dict(mode=mode,argv=cmd,cwd=str(ROOT),env={'CUDA_VISIBLE_DEVICES':'2'}))
        (out/'commands.json').write_text(json.dumps(commands,indent=2)+'\n')
        before=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True)
        (folder/'gpu_before.txt').write_text(before)
        row=next(r for r in before.splitlines() if int(r.split(',')[0])==2)
        assert int(row.split(',')[1])<100, 'GPU2 occupied before model creation'
        begin=time.time()
        with (folder/'run.log').open('w') as log, (folder/'resources.jsonl').open('w') as monitor:
            proc=subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
            while proc.poll() is None:
                sample=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True)
                monitor.write(json.dumps(dict(time=time.time(),gpu=sample))+'\n');monitor.flush()
                time.sleep(5)
        (folder/'exit.json').write_text(json.dumps(dict(code=proc.returncode,wall_sec=time.time()-begin),indent=2)+'\n')
        if proc.returncode:raise SystemExit(f'Run {index} {mode} failed: {folder}/run.log')
        result=json.loads((folder/'result.json').read_text())
        print(index,mode,[round(r['tpot_ms'],3) for r in result['requests']],flush=True)


if __name__=='__main__':main()
