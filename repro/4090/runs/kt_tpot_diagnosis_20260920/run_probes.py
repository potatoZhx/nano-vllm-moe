import subprocess,os,json,fcntl
from pathlib import Path
root=Path(__file__).resolve().parent
lock=open('/home/linke/deepseek_budget_length_20260919/runner.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
assert int(subprocess.check_output(['nvidia-smi','-i','1','--query-gpu=memory.used','--format=csv,noheader,nounits']).decode().strip())<100
for name,lib in [('bad_mapping','/home/linke/deepseek_budget_length_20260919/affinity_guard.so'),('native',''),('unique_mapping',str(root/'affinity_unique.so'))]:
 out=root/name;out.mkdir(exist_ok=True);env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES='1',PYTHONUNBUFFERED='1',OMP_NUM_THREADS='16',MKL_NUM_THREADS='16',OPENBLAS_NUM_THREADS='16',NUMEXPR_NUM_THREADS='16')
 env.pop('LD_PRELOAD',None)
 if lib:env['LD_PRELOAD']=lib
 with (out/'worker.log').open('w') as f:subprocess.run(['/home/linke/miniconda3/envs/ktransformers/bin/python',str(root/'probe.py'),str(out)],env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
 print(name, 'complete',flush=True)
