"""Wait for the serial runner, then produce artifacts even if the client disconnects."""
import json
import subprocess
import time
from common import *

while True:
    status=json.loads((ROOT/'status.json').read_text())
    if status['state'] in ('main_complete','needs_inspection'):
        break
    time.sleep(10)
python=str(PYTHONS['CACHED'])
for script in ('report.py','audit.py'):
    subprocess.run([python,str(ROOT/'scripts'/script)],cwd=ROOT,check=True,env=environment())
