import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from common import *
groups=json.loads((ROOT/'summary.json').read_text())
fig,ax=plt.subplots(figsize=(8,5))
for name,color in [('CACHED','#df565a'),('MoE-SpAc','#55a45b')]:
    rows=sorted([r for r in groups if r['system']==name],key=lambda r:r['hbm_budget_gib'])
    ax.plot([r['hbm_budget_gib'] for r in rows],[r['request_mean_tpot_ms'] for r in rows],'o-',label=name,color=color)
baseline=[r for r in groups if r['system']=='KTransformers']
if baseline:ax.axhline(baseline[0]['request_mean_tpot_ms'],color='#4c78a8',linestyle='--',label='KTransformers native CPU experts (one measurement)')
ax.set_xticks([12,15,18,21]);ax.set_xlabel('GPU memory budget (GiB)');ax.set_ylabel('Mean per-request native TPOT (ms/token)')
ax.grid(alpha=.25);ax.legend(fontsize=8);fig.tight_layout()
fig.savefig(ROOT/'request_mean_tpot.png',dpi=180);fig.savefig(ROOT/'request_mean_tpot.pdf')
