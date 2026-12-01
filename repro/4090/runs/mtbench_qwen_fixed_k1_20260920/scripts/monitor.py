"""Persist 15-minute progress snapshots without touching inference state."""
import json,time,subprocess,os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
while True:
    state=json.loads((ROOT/'status.json').read_text())
    snapshot=dict(timestamp=time.time(),status=state,completed_requests=len(list((ROOT/'main').glob('B*/K*/*/result.json'))),completed_groups=len(list((ROOT/'main').glob('B*/K*/complete.json'))))
    snapshot['gpu']=subprocess.check_output(['nvidia-smi','-i','1','--query-gpu=memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True).strip()
    if state.get('pid'):
        try:os.kill(state['pid'],0);snapshot['worker_alive']=True
        except ProcessLookupError:snapshot['worker_alive']=False
    with (ROOT/'progress.jsonl').open('a') as f:f.write(json.dumps(snapshot)+'\n')
    if state['state'] in ['complete','needs_inspection']:break
    for _ in range(15):
        time.sleep(60)
        current=json.loads((ROOT/'status.json').read_text())
        if current['state'] in ['complete','needs_inspection']:break
