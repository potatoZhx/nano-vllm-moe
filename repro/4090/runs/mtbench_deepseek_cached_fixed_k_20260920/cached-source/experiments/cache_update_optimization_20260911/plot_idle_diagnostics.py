"""Export measured baseline pairs and separate CUDA diagnostic mechanisms."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent


def main():
    old = json.loads((HERE/'idle_gpu2_historical_correctness_abba_r1/comparison.json').read_text())
    paths = json.loads((HERE/'idle_gpu2_baseline_paths_abba_r1/comparison.json').read_text())
    pairs = [old['comparisons'][0], *paths['comparisons']]
    traces = [json.loads((HERE/'idle_gpu2_cuda_traces_r1'/f'r0_{name}'/'trace_summary.json').read_text())
              for name in ['qwen_cache_update', 'qwen_cache_update_copy', 'qwen_cache_update_system_target_wait']]
    colors = ['#7b8794', '#16796f']
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 8.1))
    labels = [('Historical', 'Correctness'), ('Correctness', 'Pair copy'), ('Correctness', 'Cyclic + C')]
    for ax, pair, tick in zip(axes[0], pairs, labels):
        means = [pair['control_tpot_ms'], pair['variant_tpot_ms']]
        ax.plot([0, 1], means, color='#c8cdd2', linewidth=1.5)
        ax.scatter([0, 1], means, color=colors, s=110, zorder=3)
        for x, mean in enumerate(means):
            ax.text(x, mean+.07, f'{mean:.2f}', ha='center', fontsize=11)
        low, high = pair['prompt_bootstrap_95_reduction']
        ax.set_title(f"Reduction {pair['reduction']*100:+.2f}%\n95% prompt CI [{low*100:+.2f}, {high*100:+.2f}]%", fontsize=11)
        ax.set_xticks([0, 1], tick)
        ax.set_xlim(-.5, 1.5)
        ax.set_ylim(23, 26.4)
        ax.set_ylabel('Mean TPOT (ms/token)')
        ax.grid(axis='y', alpha=.18)
        ax.set_axisbelow(True)
    names = ['Cyclic', '+ pair copy', 'System + wait']
    x = np.arange(3)
    overlap = [t['expert_h2d_overlap_fraction']*100 for t in traces]
    ax = axes[1, 0]
    ax.bar(x, overlap, color=colors[1], label='Overlaps other kernels')
    ax.bar(x, 100-np.array(overlap), bottom=overlap, color='#dfe4e8', label='Outside those intervals')
    for i, value in enumerate(overlap):
        ax.text(i, value/2, f'{value:.1f}%', ha='center', color='white')
    ax.set_xticks(x, names, fontsize=9)
    ax.set_ylabel('Weight H2D busy time (%)')
    ax.set_title('Observed transfer overlap')
    ax.legend(fontsize=8, loc='upper left')
    ax = axes[1, 1]
    dma = [t['metadata_d2h_busy_ms']*1000/t['metadata_d2h_count'] for t in traces]
    gap = [t['metadata_submit_return_to_dma_start']['mean_us'] for t in traces]
    ax.bar(x-.18, dma, width=.35, label='DMA busy / copy', color=colors[1])
    ax.bar(x+.18, gap, width=.35, label='Submit return to DMA start', color='#cd743f')
    ax.set_yscale('log')
    ax.set_ylim(1, 1e5)
    ax.set_xticks(x, names, fontsize=9)
    ax.set_ylabel('Microseconds per metadata copy (log)')
    ax.set_title('Metadata transport versus queue gap')
    ax.legend(fontsize=8, loc='upper left')
    ax = axes[1, 2]
    copy_us = [traces[0]['expert_d2d_dma_busy_ms']*1000/(traces[0]['expert_d2d_dma_count']/2),
               *[t['paired_copy_kernel']['mean_us'] for t in traces[1:]]]
    ax.bar(x, copy_us, color=[colors[0], colors[1], colors[1]], width=.6)
    for i, value in enumerate(copy_us):
        ax.text(i, value+.15, f'{value:.2f}', ha='center')
    ax.set_ylim(0, 16)
    ax.set_xticks(x, names, fontsize=9)
    ax.set_ylabel('GPU copy time / expert (microseconds)')
    ax.set_title('9 MiB D2D publication copy')
    fig.suptitle('Qwen, ratio 0.3125, GPU2: idle-host measurements (2026-09-12 UTC)', fontsize=15)
    fig.text(.5, .025, 'Top: independent 8 x 128 ABBA pairs; all three confidence intervals include zero.\n'
             'Bottom: separate 1 x 64 CUPTI/NVTX traces with different generation trajectories; not TPOT evidence.\n'
             'GPU intervals use the host decode envelope. Overlap does not prove deadline readiness; queue gaps are not additive.',
             ha='center', fontsize=9)
    fig.tight_layout(rect=(0, .11, 1, .94), h_pad=3.)
    output = HERE/'plots'
    output.mkdir(exist_ok=True)
    for extension in ['png', 'pdf', 'svg']:
        fig.savefig(output/f'idle_baseline_and_transfer_20260912.{extension}', dpi=180)


if __name__ == '__main__':
    main()
