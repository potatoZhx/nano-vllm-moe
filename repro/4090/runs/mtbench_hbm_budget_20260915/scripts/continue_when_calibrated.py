import subprocess,time
from common import *
while True:
    state=json.loads((ROOT/'status.json').read_text()).get('state')
    if state=='needs_inspection':raise SystemExit('Initial calibration needs inspection')
    if state=='cached_calibration_complete' and (ROOT/'metadata/spac_tokenizer_verification.json').exists():break
    time.sleep(10)
with (ROOT/'main.log').open('a') as f:
    subprocess.run([sys.executable,str(ROOT/'scripts/run.py'),'--phase','all'],stdout=f,stderr=subprocess.STDOUT,check=True)
