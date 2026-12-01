#!/usr/bin/env python3
"""Extract and plot per-round verify latency, CPU compute and acceptance."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
COLORS={'off':'#75869a','on':'#26905b'}


def read_csv(path:Path)->list[dict]:
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))


def write_csv(path:Path,rows:list[dict])->None:
    with path.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)


def summarize(rows:list[dict])->dict:
    result={}
    for mode in ('off','on'):
        selected=[r for r in rows if r['mode']==mode]
        full=[r for r in selected if int(r['draft_count'])==4]
        drafted=sum(int(r['draft_count']) for r in selected)
        accepted=sum(int(r['accepted_draft_tokens']) for r in selected)
        distribution=Counter(int(r['accepted_draft_tokens']) for r in full)
        result[mode]=dict(rounds=len(selected),full_k4_rounds=len(full),
            tail_rounds=len(selected)-len(full),drafted_tokens=drafted,
            accepted_draft_tokens=accepted,acceptance_fraction=accepted/drafted,
            full_k4_mean_accepted=sum(int(r['accepted_draft_tokens']) for r in full)/len(full),
            full_k4_acceptance_distribution={str(k):distribution.get(k,0) for k in range(5)})
    result['notes']=[
        'Acceptance is reconstructed from stored token snapshots and checked against each proposed draft prefix.',
        'OFF and ON are independent trajectories; equal round indices cease to imply equal contexts after their accepted lengths diverge.',
        'Tail rounds reserve one verify token and therefore use K below four.'
    ]
    return result


def extract(source:Path)->None:
    rows=[]
    for mode in ('off','on'):
        path=source.resolve()/'profile'/f'{mode}_round_acceptance.csv'
        selected=read_csv(path)
        assert selected and all(r['mode']==mode for r in selected)
        rows.extend(selected)
    write_csv(HERE/'round_acceptance.csv',rows)
    (HERE/'acceptance_summary.json').write_text(json.dumps(summarize(rows),indent=2)+'\n')


def plot()->None:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    rows=read_csv(HERE/'round_acceptance.csv')
    summary=json.loads((HERE/'acceptance_summary.json').read_text())
    fig,axes=plt.subplots(3,1,figsize=(13,9),sharex=True,
                          gridspec_kw={'height_ratios':[1,1,1.08]})
    for mode,offset in (('off',-.18),('on',.18)):
        selected=[r for r in rows if r['mode']==mode]
        x=[int(r['round']) for r in selected]
        color=COLORS[mode]
        axes[0].plot(x,[float(r['verify_ms']) for r in selected],'.-',lw=1.8,
                     ms=5,color=color,label=mode.upper())
        axes[1].plot(x,[float(r['verify_cpu_ms']) for r in selected],'.-',lw=1.8,
                     ms=5,color=color,label=mode.upper())
        for r in selected:
            round_id=int(r['round']);accepted=int(r['accepted_draft_tokens'])
            tail=int(r['draft_count'])<4
            axes[2].bar(round_id+offset,accepted,width=.34,color=color,
                        edgecolor=color,hatch='///' if tail else None,alpha=.94)
            axes[2].text(round_id+offset,accepted+.08,str(accepted),ha='center',
                         fontsize=8,color=color)
            if tail:
                axes[2].text(round_id+offset,4.65,f"K={r['draft_count']}",ha='center',
                             fontsize=7,color=color,rotation=90)
                axes[0].scatter(round_id,float(r['verify_ms']),marker='s',s=60,
                                facecolors='none',edgecolors=color,lw=1.5)
                axes[1].scatter(round_id,float(r['verify_cpu_ms']),marker='s',s=60,
                                facecolors='none',edgecolors=color,lw=1.5)
        axes[2].axhline(summary[mode]['full_k4_mean_accepted'],color=color,
                        ls=':',lw=1.25,alpha=.8)
    axes[0].set_ylabel('Verify elapsed (ms)')
    axes[1].set_ylabel('CPU expert body (ms)')
    axes[2].set_ylabel('Accepted draft tokens')
    axes[2].set_ylim(0,5.25)
    max_round=max(int(r['round']) for r in rows)
    axes[2].set_xticks(range(max_round+1))
    axes[2].set_xlabel('Round index (zero-based)')
    for ax in axes:
        ax.grid(axis='y',alpha=.16)
        ax.spines[['top','right']].set_visible(False)
    axes[0].legend(loc='upper right',frameon=False,ncol=2)
    axes[2].legend(handles=[
        Line2D([0],[0],color=COLORS['off'],lw=5,label=f"OFF full-K mean {summary['off']['full_k4_mean_accepted']:.2f}/4"),
        Line2D([0],[0],color=COLORS['on'],lw=5,label=f"ON full-K mean {summary['on']['full_k4_mean_accepted']:.2f}/4"),
        Line2D([0],[0],color='#555',marker='s',markerfacecolor='none',lw=0,label='Tail round (K<4)'),
    ],loc='upper right',frameon=False,ncol=3)
    fig.suptitle('Adaptive-budget prefetch · every profiled verify round',
                 fontsize=14,fontweight='bold')
    fig.text(.015,.012,
        'Acceptance is reconstructed token by token. OFF and ON are independent trajectories; '
        'the same round index does not imply the same context after acceptance diverges.\n'
        'Profile timings include instrumentation overhead; the unprofiled ABBA run is the latency result.',
        fontsize=8.3,linespacing=1.35)
    fig.tight_layout(rect=(0,.075,1,.955),h_pad=1.0)
    for extension in ('png','pdf','svg'):
        fig.savefig(HERE/f'round_acceptance.{extension}',dpi=220)
    plt.close(fig)


def main()->None:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,
        help='Source qwen_adaptive_budget_k4 experiment; required with --extract')
    parser.add_argument('--extract',action='store_true')
    args=parser.parse_args()
    if args.extract:
        if args.source is None: parser.error('--extract requires --source')
        extract(args.source)
    for required in ('round_acceptance.csv','acceptance_summary.json'):
        if not (HERE/required).exists(): parser.error(f'missing {required}; run --extract first')
    plot()
    print(json.dumps(json.loads((HERE/'acceptance_summary.json').read_text()),indent=2))


if __name__=='__main__':
    main()
