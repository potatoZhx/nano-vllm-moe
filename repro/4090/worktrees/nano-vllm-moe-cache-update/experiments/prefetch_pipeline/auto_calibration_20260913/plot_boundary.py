"""Compare source-boundary placement using actual GPU and DMA timestamps."""
import csv
from pathlib import Path
import sqlite3

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
OLD = Path('/home/linke/nano-vllm-moe-cache-update/experiments/prefetch_pipeline/qwen_incremental_k4_20260913_0320/profile')
COLORS = ['#c95f29', '#2c8f66', '#8361bb', '#bc528a']


def rows(path):
    with path.open(newline='') as handle:
        return list(csv.DictReader(handle))


def main():
    fig, axes = plt.subplots(2, 1, figsize=(12, 6), constrained_layout=True)
    for ax, folder, title in zip(axes, [OLD, HERE / 'profile'],
                                 ['Original: host boundaries run ahead of GPU',
                                  'Calibrated: transfers released at device segment boundaries']):
        segs = [r for r in rows(folder / 'on_segments.csv') if r['phase'] == 'verify' and r['round'] == '2']
        copies = [r for r in rows(folder / 'prefetch_dma.csv') if r['source'] == 'verify_boundary'
                  and r['source_round'] == '2']
        lo = min(float(segs[0]['start_ms']), min(float(r['dma_start_ms']) for r in copies)) - .3
        hi = float(segs[-1]['end_ms']) + .3
        db = sqlite3.connect(f'file:{folder / "on.sqlite"}?mode=ro', uri=True)
        origin = db.execute("SELECT start FROM NVTX_EVENTS WHERE text='round:R0'").fetchone()[0]
        kernels = db.execute('SELECT start,end FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE end>? AND start<?',
                             (int(origin + lo * 1e6), int(origin + hi * 1e6))).fetchall()
        db.close()
        ax.broken_barh([((a - origin) / 1e6 - lo, (b - a) / 1e6) for a, b in kernels],
                       (2.7, .5), facecolors='#28679c')
        for row in copies:
            a, b = float(row['dma_start_ms']), float(row['dma_end_ms'])
            source = (int(row['target_segment']) - 1) % 4
            ax.broken_barh([(a - lo, b - a)], (1.7, .5), facecolors=COLORS[source])
        cpus = [r for r in rows(folder / 'on_cpu_layers.csv') if r['uid'].startswith('R2:verify:')]
        ax.broken_barh([(float(r['start_ms']) - lo, float(r['duration_ms'])) for r in cpus
                       if int(r['routes']) > 0], (.7, .5), facecolors='#58a270')
        for seg in segs:
            start, end = float(seg['start_ms']) - lo, float(seg['end_ms']) - lo
            ax.axvspan(start, end, alpha=.04, color='black')
            ax.axvline(start, color='#777777', lw=.6, ls='--')
            ax.text((start + end) / 2, 3.5, 'S' + seg['segment'], ha='center', fontsize=10)
        ax.set(yticks=[.95, 1.95, 2.95], yticklabels=['CPU experts', 'Weight H2D', 'GPU kernels'],
               ylim=(.35, 3.9), xlim=(0, hi - lo), xlabel='Time within R2 verify window (ms)', title=title)
        ax.spines[['top', 'right']].set_visible(False)
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color=COLORS[i], label=f'Source S{i} -> target S{(i + 1) % 4}')
                        for i in range(4)], loc='outside lower center', ncol=4)
    for suffix in ['png', 'pdf', 'svg']:
        fig.savefig(HERE / f'boundary_comparison.{suffix}', dpi=170)


if __name__ == '__main__':
    main()
