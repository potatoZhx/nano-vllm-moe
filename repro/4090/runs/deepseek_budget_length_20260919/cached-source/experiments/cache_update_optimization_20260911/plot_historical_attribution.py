"""Plot disjoint wall phases and selected diagnostics from the original ABBA."""
import argparse
import hashlib
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('analysis', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    data = json.loads(args.analysis.read_text())
    a, b = [data['groups'][g]['mean_per_run'] for g in ['historical', 'incremental']]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.7))
    blue, orange = '#386cb0', '#e78a32'
    ax = axes[0]
    bottoms = np.zeros(2)
    for key, label, color in [('draft_total_ms','Draft phase',orange),
                              ('verify_ready_ms','Verify + acceptance',blue),
                              ('step_remainder_ms','Remaining step work','#aaaaaa')]:
        vals = np.array([a[key],b[key]]) / 1000
        ax.bar([0,1], vals, bottom=bottoms, label=label, color=color, width=.6)
        if key != 'step_remainder_ms':
            for i,v in enumerate(vals): ax.text(i,bottoms[i]+v/2,f'{v:.3f}',ha='center',va='center',color='white')
        bottoms += vals
    for i,v in enumerate(bottoms): ax.text(i,v+.35,f'{v:.3f} s',ha='center',fontweight='bold')
    ax.set(xticks=[0,1],xticklabels=['Historical','Incremental'],ylabel='Seconds / 8 requests',ylim=(0,29),
           title='Verify savings lose to draft overhead')
    ax.legend(fontsize=8,loc='lower left')
    ax = axes[1]
    for i,(group,color,label) in enumerate([('historical',blue,'Historical'),('incremental',orange,'Incremental')]):
        vals = [data['buckets'][str(k)][group]['ready_ms'] for k in [3,4]]
        pos=np.arange(2)+(i-.5)*.34
        ax.bar(pos,vals,width=.34,color=color,label=label)
        for xx,v in zip(pos,vals): ax.text(xx,v+.5,f'{v:.2f}',ha='center',fontsize=9)
    ax.set(xticks=[0,1],xticklabels=['3 tokens\n280 / 86 calls','4 tokens\n189 / 201 calls'],
           ylabel='ms / verify, including acceptance',ylim=(0,48),title='Benefit varies with verify length')
    ax.legend(fontsize=8,loc='lower left')
    ax = axes[2]
    keys=['h2d_ready_event_host_wait_ms','publish_host_ms','draft_buffer_reuse_wait_ms']
    for i,(values,color,label) in enumerate([(a,blue,'Historical'),(b,orange,'Incremental')]):
        vals=[values[k] for k in keys];pos=np.arange(3)+(i-.5)*.34
        ax.bar(pos,vals,width=.34,color=color,label=label)
        for xx,v in zip(pos,vals): ax.text(xx,v+24,f'{v:.0f}',ha='center',fontsize=9)
    ax.set(xticks=[0,1,2],xticklabels=['H2D ready\nhost wait','Publication\nhost time','Draft buffer\nreuse wait'],
           ylabel='ms / 8 requests; timers overlap',ylim=(0,2260),title='Less waiting does not remove publication')
    ax.legend(fontsize=8,loc='upper left')
    for ax in axes:
        ax.spines[['top','right']].set_visible(False)
        ax.grid(axis='y',alpha=.18);ax.set_axisbelow(True)
    fig.suptitle('Original-window ABBA: historical 24.743 vs incremental 25.291 ms/token',fontsize=14)
    fig.text(.5,.015,'GPU2 | MMLU-Pro offset16 | 8 x 128 per run | 2 repeats per version | bucket comparisons are descriptive',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.055,1,.92))
    args.output.parent.mkdir(parents=True,exist_ok=True)
    for suffix in ['png','pdf','svg']:
        fig.savefig(args.output.with_suffix('.'+suffix),dpi=180)
    plt.close(fig)
    svg=args.output.with_suffix('.svg')
    svg.write_text('\n'.join(line.rstrip() for line in svg.read_text().splitlines())+'\n')
    args.output.with_suffix('.source.json').write_text(json.dumps(dict(
        analysis=str(args.analysis),analysis_sha256=hashlib.sha256(args.analysis.read_bytes()).hexdigest()),indent=2)+'\n')


if __name__=='__main__':
    main()
