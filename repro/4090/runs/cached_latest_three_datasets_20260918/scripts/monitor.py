import json,time
from pathlib import Path
r=Path(__file__).resolve().parents[1];last=time.monotonic();previous='mmlu_pro'
while True:
 s=json.loads((r/'status.json').read_text())
 if s['state'] in ['complete','needs_inspection']:
  print(json.dumps(s),flush=True);print((r/'main.log').read_text()[-2500:],flush=True);break
 if time.monotonic()-last>=900 or s['dataset']!=previous:
  s['progress']={d:json.loads(p.read_text())['completed'] if (p:=r/d/'progress.json').exists() else 0 for d in ['mmlu_pro','mt_bench','humaneval']};print(json.dumps(s),flush=True);last=time.monotonic();previous=s['dataset']
 time.sleep(30)
