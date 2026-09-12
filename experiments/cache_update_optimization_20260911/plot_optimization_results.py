"""Plot complete paired comparisons, retaining excluded groups explicitly."""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


LABELS = {
    'qwen_cache_update': 'Cyclic + causal C',
    'qwen_cache_update_stats': 'NumPy route statistics',
    'qwen_cache_update_system': 'Combined CPU/copy changes',
    'qwen_cache_update_lfu': 'LFU eviction',
    'qwen_cache_update_margin': 'LRU admission margin 0.25',
    'qwen_cache_update_budget2': 'Draft budget 2',
    'qwen_cache_update_budget4': 'Draft budget 4',
    'qwen_cache_update_signal': 'Signal admission',
    'qwen_cache_update_gpu_meta': 'Fused GPU histogram',
    'qwen_cache_update_packed': 'Packed H2D',
    'qwen_cache_update_lru_tie': 'LRU + frequency ties',
    'qwen_cache_update_latest_history': 'Latest history window',
    'qwen_cache_update_system_yield': 'CPU/copy changes + yield',
    'qwen_cache_update_system_yield_early': 'CPU/copy + yield + early history',
    'qwen_cache_update_target_wait': 'Target-stream wait; no drain',
    'qwen_cache_update_margin_prune': 'Pruned margin admission',
    'qwen_cache_update_backfill': 'Fresh history backfill',
    'qwen_cache_update_lazy_rank': 'Lazy rank cache',
    'qwen_cache_update_packed_slab': 'Packed H2D + host slabs',
    'qwen_cache_update_packed_slab_lazy': 'Slabs + lazy rank cache',
    'qwen_cache_update_packed_slab_backfill': 'Slabs + fresh-history backfill',
    'qwen_cache_update_packed_slab_streaming': 'Slabs + candidate cursor',
    'qwen_cache_update_packed_slab_published': 'Slabs + cursor + early publication',
    'qwen_cache_update_packed_slab_snapshots': 'Slabs + versioned snapshots',
    'qwen_cache_update_packed_slab_snapshots_reuse': 'Reuse unchanged snapshot candidates',
    'qwen_cache_update_packed_slab_snapshots_incremental': 'Incremental published rank order',
    'qwen_cache_update_packed_slab_snapshots_expiry': 'Expire history on observation',
    'qwen_cache_update_packed_slab_lazy_target_wait': 'Lazy rank + target-stream wait',
    'qwen_cache_update_packed_slab_target_wait': 'Slabs + target-stream wait',
    'qwen_cache_update_packed_slab_history': 'Retain resident history observations',
    'qwen_cache_update_packed_slab_history_backfill': 'Retain history + protected backfill',
    'qwen_cache_update_packed_slab_lazy_history': 'Lazy rank + retained history',
    'qwen_cache_update_packed_slab_lazy_history_backfill': 'Lazy rank + retained history + backfill',
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('comparisons', nargs='+', type=Path)
    parser.add_argument('--output', type=Path, required=True, help='Output stem; emits PNG/PDF/SVG and source JSON')
    parser.add_argument('--title', default='Qwen cache update: complete ABBA comparisons')
    args = parser.parse_args()
    rows, sources = [], []
    for path in args.comparisons:
        data = json.loads(path.read_text())
        sources.append(dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
        workload = data['runs'][0]['workload']
        for result in data['comparisons']:
            rows.append(dict(**result, batch=path.parent.name, workload=workload))
    if not rows:
        raise ValueError('No complete comparisons')
    fig, ax = plt.subplots(figsize=(12.4, max(5.2, len(rows)*.44+2.2)))
    labels, seen = [], {}
    for index, row in enumerate(rows):
        profile = row['profile']
        seen[profile] = seen.get(profile, 0) + 1
        label = LABELS.get(profile, profile.removeprefix('qwen_cache_update_'))
        if seen[profile] > 1:
            label += f' (run {seen[profile]})'
        label += f"  [n={row['workload']['samples']}]"
        if row['control'] != 'qwen_cache_update':
            label += '\n  control: ' + LABELS.get(row['control'], row['control'].removeprefix('qwen_cache_update_'))
        labels.append(label)
        point = row['reduction'] * 100
        low, high = [v*100 for v in row['prompt_bootstrap_95_reduction']]
        if not row['eligible_for_performance_claim']:
            reasons = []
            if not row.get('fresh_control_stable', False):
                reasons.append(f"control drift {row['control_drift']*100:.1f}%")
            if not row.get('same_external_gpu_jobs', True):
                reasons.append("external GPU jobs changed")
            if not row.get('same_kv_capacity', True):
                reasons.append("KV capacity changed")
            if not row.get('source_consistent', True):
                reasons.append("source changed")
            if row.get('protocol_exclusions') or not row.get('configuration_valid', True):
                reasons.append("protocol/configuration mismatch")
            ax.text(.99, index, "Excluded; " + "; ".join(reasons or ["incomplete resource evidence"]),
                    transform=ax.get_yaxis_transform(), ha='right', va='center', color='#7b7b7b', fontsize=9)
            continue
        color = '#1f7750' if low > 0 else '#ad3b38' if high < 0 else '#416b86'
        ax.plot([low, high], [index, index], color=color, linewidth=2)
        ax.plot(point, index, 'o', color=color, markersize=6)
        ax.text(.99, index, f"{row['control_tpot_ms']:.2f} → {row['variant_tpot_ms']:.2f} ms",
                transform=ax.get_yaxis_transform(), ha='right', va='center', fontsize=9, color='#333333')
    eligible = [r for r in rows if r['eligible_for_performance_claim']]
    lows = [r['prompt_bootstrap_95_reduction'][0]*100 for r in eligible]
    highs = [r['prompt_bootstrap_95_reduction'][1]*100 for r in eligible]
    left, right = min([-5., *lows])-2., max([5., *highs])+2.
    ax.set_xlim(left, right+(right-left)*.42)
    ax.set_yticks(range(len(rows)), labels, fontsize=9)
    ax.set_ylim(len(rows)-.4, -.6)
    ax.axvline(0, color='#999999', linewidth=1, linestyle='--')
    ax.grid(axis='x', alpha=.15)
    ax.set_xlabel('TPOT reduction relative to each fresh control (%)  ·  positive is faster')
    ax.set_title(args.title, fontsize=14, loc='left', pad=18)
    for spine in ('top', 'right', 'left'):
        ax.spines[spine].set_visible(False)
    ax.tick_params(axis='y', length=0)
    fig.text(.035, .02,
             'Points and 95% paired-prompt bootstrap intervals; these do not remove shared-host noise or selection bias.\n'
             'Excluded groups are retained without effect estimates. Each row uses its own fresh control.',
             fontsize=9, color='#555555')
    fig.tight_layout(rect=(0, .06, 1, 1))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for extension in ('png', 'pdf', 'svg'):
        fig.savefig(args.output.with_suffix('.'+extension), dpi=180, bbox_inches='tight')
    args.output.with_suffix('.json').write_text(json.dumps(dict(title=args.title, sources=sources, comparisons=rows), indent=2)+'\n')


if __name__ == '__main__':
    main()
