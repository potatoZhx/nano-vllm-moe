import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
rows=json.loads((ROOT/'summary.json').read_text())
fig,ax=plt.subplots(figsize=(8,5))
for k in [2,3,4,6,8]:
 s=sorted([r for r in rows if r['k']==k],key=lambda r:r['budget_gib'])
 ax.plot([r['budget_gib'] for r in s],[r['tpot_ms'] for r in s],marker='o',label=f'Fixed K={k}')
s=[r for r in rows if r['k']==2]
ax.plot([r['budget_gib'] for r in s],[r['dynamic_k_tpot_ms'] for r in s],'k--s',label='Dynamic K (Sep 17)')
ax.set(xlabel='HBM budget (GiB)',ylabel='Mean request TPOT (ms/token)',title='CACHED — MT-Bench first 40 requests, one run',xticks=[12,15,18,21,24])
ax.legend();ax.grid(alpha=.25);fig.tight_layout()
for ext in ['png','svg','pdf']:fig.savefig(ROOT/f'tpot_by_budget.{ext}',dpi=180)
