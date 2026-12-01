import subprocess,time,fcntl
from common import *
PREVIOUS=HOME/'mtbench_legacy_config_budget_20260917';CAPS=json.loads((ROOT/'metadata/capacities.json').read_text())
def status(**kw):write(ROOT/'status.json',dict(updated_at=time.time(),**kw))
def announce(msg):print(time.strftime('%Y-%m-%d %H:%M:%S'),msg,flush=True)
def run(b,requests):
 slots=json.loads((ROOT/'metadata/capacities.json').read_text())[str(b)]['slots'];model=ROOT/'models'/f'slots_{slots}.gguf'
 out=ROOT/('main' if requests=='all' else 'calibration')/'MoE-SpAc'/f'B{b}'
 if (out/'complete.json').exists():
  assert json.loads((out/'complete.json').read_text()).get('ok'),f'Recorded failure requires inspection: {out}'
  return
 if list(out.glob('*/result.json')):raise RuntimeError(f'Partial group requires inspection: {out}')
 out.mkdir(parents=True,exist_ok=True)
 argv=[str(PYTHONS['MoE-SpAc']),str(ROOT/'scripts/worker.py'),'--system','MoE-SpAc','--hbm',str(b),'--slots',str(slots),'--out',str(out),'--requests',requests,'--gguf',str(model)]
 write(out/'launch_command.json',argv);announce(f'Start B{b} slots={slots} {out.relative_to(ROOT)}')
 with (out/'worker.log').open('w') as f:
  p=subprocess.Popen(argv,cwd=REPOS['MoE-SpAc'],env=environment(),stdout=f,stderr=subprocess.STDOUT)
  status(state='running' if requests=='all' else 'calibrating',budget=b,pid=p.pid,out=str(out))
  while p.poll() is None:time.sleep(3)
 assert p.returncode==0,f'Worker failed {out}; inspect measured memory before capacity changes'
 assert json.loads((out/'complete.json').read_text()).get('ok')
 peak=json.loads((out/'gpu_memory_summary.json').read_text())['peak_bytes']
 limit=min(b*2**30,25757220864)-(256*2**20 if requests!='all' else 0)
 assert peak<=limit,f'Memory exceeds budget/headroom: {out}, {peak}'
 announce(f'End B{b}: peak={peak/2**30:.3f} GiB')
def main():
 lock=(ROOT/'runner.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 try:
  info=json.loads((ROOT/'metadata/spac_binary_hash.json').read_text());assert file_hash(info['path'])==info['sha256']
  for b in [15,18,21,24,12]:
   slots=json.loads((ROOT/'metadata/capacities.json').read_text())[str(b)]['slots'];model=ROOT/'models'/f'slots_{slots}.gguf';status(state='preparing_gguf',budget=b,slots=slots)
   with (ROOT/'gguf.log').open('a') as f:subprocess.run([str(PYTHONS['MoE-SpAc']),str(ROOT/'scripts/gguf_capacity.py'),'--slots',str(slots),'--out',str(model)],stdout=f,stderr=subprocess.STDOUT,check=True)
   cmd=json.loads((PREVIOUS/f'main/MoE-SpAc/B{b}/81/command.json').read_text());cmd[cmd.index('-m')+1]=str(model)
   probe=PREVIOUS/'thread_diagnosis/params_probe'
   command=['taskset','-c','32-63',str(probe)]+cmd[1:]+['-t','16','-tb','16','-td','16','-tbd','16']
   checked=subprocess.run(command,env=environment(),capture_output=True,text=True,check=True)
   write(ROOT/'metadata'/f'B{b}_thread_parameter_probe.json',dict(command=command,stdout=checked.stdout,stderr=checked.stderr))
   assert 'target=16 batch=16 draft=16 draft_batch=16' in checked.stdout and 'explicit_OpenMP_team=16' in checked.stdout
   run(b,'81,133')
  write(ROOT/'metadata/final_config.json',dict(capacities=json.loads((ROOT/'metadata/capacities.json').read_text()),native_threads=16,frozen_at=time.time()))
  for b in BUDGETS:
   run(b,'all');subprocess.run([sys.executable,str(ROOT/'scripts/report.py')],check=True)
  subprocess.run([sys.executable,str(ROOT/'scripts/audit.py')],check=True)
  subprocess.run([str(PYTHONS['MoE-SpAc']),str(ROOT/'scripts/plot.py')],check=True)
  status(state='complete',finished_at=time.time());announce('Complete 400/400')
 except Exception as e:status(state='needs_inspection',error=str(e));raise
if __name__=='__main__':main()
