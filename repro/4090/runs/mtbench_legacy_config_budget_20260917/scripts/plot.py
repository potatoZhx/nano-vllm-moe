from common import *
import csv
try:
 import matplotlib
except ModuleNotFoundError:
 os.execv(str(PYTHONS['MoE-SpAc']),[str(PYTHONS['MoE-SpAc']),__file__])
matplotlib.use('Agg')
import matplotlib.pyplot as plt
rows=json.loads((ROOT/'summary.json').read_text())
with (ROOT/'metadata/kt_reused_summary.csv').open() as f:kt=float(next(r for r in csv.DictReader(f) if r['dataset']=='mt_bench')['decode_tpot_ms_mean'])
for key,name,label in [('hbm_budget_gib','tpot_by_budget','Nominal GPU memory budget (GiB)'),('actual_peak_gib','tpot_by_actual_memory','Measured peak GPU memory (GiB)')]:
 fig,ax=plt.subplots(figsize=(7,4.5))
 for system in ['CACHED','MoE-SpAc']:
    batch=sorted((r for r in rows if r['system']==system),key=lambda r:r['hbm_budget_gib'])
    ax.plot([r[key] for r in batch],[r['request_mean_tpot_ms'] for r in batch],marker='o',label=system)
 ax.axhline(kt,ls='--',color='gray',label='KTransformers (reused 2026-09-16)')
 ax.set(xlabel=label,ylabel='Mean request TPOT (ms/token)',title='MT-Bench, 80 first-turn requests per configuration')
 ax.grid(alpha=.25);ax.legend();fig.tight_layout()
 for ext in ['png','svg','pdf']:fig.savefig(ROOT/f'{name}.{ext}',dpi=180)
 plt.close(fig)
