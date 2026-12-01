"""Start the follow-up only after the full baseline run and audit succeed."""
import subprocess,time
from common import *
base=Path('/home/linke/deepseek_budget_length_20260919')
write(ROOT/'status.json',dict(state='waiting_for_all_baseline_experiments_and_audit',baseline=str(base)))
while True:
    state=json.loads((base/'status.json').read_text())
    audit=base/'audit.json'
    if state.get('state')=='complete' and audit.exists() and json.loads(audit.read_text()).get('ok'):
        break
    time.sleep(60)
subprocess.run([sys.executable,str(ROOT/'scripts/provenance.py')],check=True)
with (ROOT/'main.log').open('a') as log:
    result=subprocess.run([sys.executable,'-u',str(ROOT/'scripts/run.py')],stdout=log,stderr=subprocess.STDOUT)
raise SystemExit(result.returncode)
