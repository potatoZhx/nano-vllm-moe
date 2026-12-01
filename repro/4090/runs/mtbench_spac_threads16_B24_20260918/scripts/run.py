import subprocess,time,fcntl
from common import *
PREVIOUS=HOME/'mtbench_legacy_config_budget_20260917'
def status(**kw):write(ROOT/'status.json',dict(updated_at=time.time(),**kw))
def main():
 lock=(ROOT/'runner.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 try:
  info=json.loads((ROOT/'metadata/spac_binary_hash.json').read_text());assert file_hash(info['path'])==info['sha256']
  cmd=json.loads((PREVIOUS/'main/MoE-SpAc/B24/81/command.json').read_text())
  extra=['-t','16','-tb','16','-td','16','-tbd','16']
  probe=PREVIOUS/'thread_diagnosis/params_probe'
  checked=subprocess.run(['taskset','-c','32-63',str(probe)]+cmd[1:]+extra,env=environment(),capture_output=True,text=True,check=True)
  write(ROOT/'metadata/thread_parameter_probe.json',dict(command=[str(probe)]+cmd[1:]+extra,stdout=checked.stdout,stderr=checked.stderr))
  assert 'target=16 batch=16 draft=16 draft_batch=16' in checked.stdout and 'explicit_OpenMP_team=16' in checked.stdout
  out=ROOT/'main/MoE-SpAc/B24';out.mkdir(parents=True,exist_ok=True)
  argv=[str(PYTHONS['MoE-SpAc']),str(ROOT/'scripts/worker.py'),'--system','MoE-SpAc','--hbm','24','--slots','1106','--out',str(out),'--requests','all','--gguf',str(PREVIOUS/'models/slots_1106.gguf')]
  write(ROOT/'metadata/launch_command.json',argv)
  with (out/'worker.log').open('w') as f:
   p=subprocess.Popen(argv,cwd=REPOS['MoE-SpAc'],env=environment(),stdout=f,stderr=subprocess.STDOUT)
   status(state='running',pid=p.pid,out=str(out),started_at=time.time());print('Started MoE-SpAc B24 native threads=16',flush=True)
   while p.poll() is None:time.sleep(3)
  assert p.returncode==0,f'Worker failed: {out}'
  assert json.loads((out/'complete.json').read_text()).get('ok')
  subprocess.run([sys.executable,str(ROOT/'scripts/report.py')],check=True)
  status(state='complete',finished_at=time.time());print('Complete: 80/80',flush=True)
 except Exception as e:status(state='needs_inspection',error=str(e));raise
if __name__=='__main__':main()
