"""Visualize budget and actual submissions in an independent diagnostic trace."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent


def main():
    data = json.loads((HERE / 'profile/on.json').read_text())
    full_rounds = {r['round'] for r in data['rounds'] if not r['tail']}
    batches = [r for r in data['prefetch_audit'] if r['kind'] == 'batch'
               and r['source'] == 'verify_boundary' and r['round'] in full_rounds]
    ceiling = min(data['config']['verify_prefetch_max_per_boundary'], data['config']['prefetch_step_budget'])
    fig, axes = plt.subplots(2, 2, figsize=(10, 6), constrained_layout=True, sharex=True, sharey=True)
    rows = []
    for segment, ax in enumerate(axes.flat):
        selected = sorted([r for r in batches if (r['target_segment'] - 1) % 4 == segment], key=lambda r: r['round'])
        x = [r['round'] for r in selected]
        capacity = [min(ceiling, r['source_budget']['last_capacity']) for r in selected]
        submitted = [r['submitted'] for r in selected]
        ax.plot(x, capacity, '-o', color='#356ca5', markersize=3, label='Time budget, clipped to ceiling')
        ax.plot(x, submitted, '-s', color='#cb7337', markersize=3, label='Actually submitted')
        ax.axhline(16, color='#999999', ls='--', lw=.8, label='Committed ceiling 16')
        ax.set(title=f'Source S{segment}', xlabel='Verify round', ylabel='Experts', ylim=(0, max(24, ceiling) + 1))
        ax.spines[['top', 'right']].set_visible(False)
        for r, cap in zip(selected, capacity):
            rows.append(dict(round=r['round'], segment=segment, capacity=cap, submitted=r['submitted'],
                             predicted_source_ms=r['predicted_source_ms'], **r['source_budget']))
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='outside lower center', ncol=3, fontsize=9)
    fig.suptitle('Adaptive verify admission (Nsight diagnostic, not latency measurement)')
    for suffix in ['png', 'pdf', 'svg']:
        fig.savefig(HERE / f'budget_adaptation.{suffix}', dpi=170)
    (HERE / 'profile/budget_states.json').write_text(json.dumps(rows, indent=2) + '\n')


if __name__ == '__main__':
    main()
