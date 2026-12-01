from common import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
new=json.loads((ROOT/'summary.json').read_text());old=json.loads((HOME/'mtbench_legacy_config_budget_20260917/summary.json').read_text())
cached=[r for r in old if r['system']=='CACHED']
for key,name,label in [('hbm_budget_gib','tpot_by_budget','Nominal GPU memory budget (GiB)'),('actual_peak_gib','tpot_by_actual_memory','Measured peak GPU memory (GiB)')]:
 fig,ax=plt.subplots(figsize=(7.5,4.5))
 for rows,title in [(cached,'CACHED (reused 2026-09-17)'),(new,'MoE-SpAc (16 threads, reduced cache)')]:
  ax.plot([r[key] for r in rows],[r['request_mean_tpot_ms'] for r in rows],marker='o',label=title)
 ax.axhline(50.44732692656199,ls='--',color='gray',label='KTransformers (reused 2026-09-16)')
 ax.set(xlabel=label,ylabel='Mean request TPOT (ms/token)',title='MT-Bench, 80 first-turn requests per configuration')
 ax.grid(alpha=.25);ax.legend();fig.tight_layout()
 for ext in ['png','svg','pdf']:fig.savefig(ROOT/f'{name}.{ext}',dpi=180)
 plt.close(fig)
