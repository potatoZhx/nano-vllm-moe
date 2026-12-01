#!/usr/bin/env python3
"""Plot adaptive verify capacity and actual submissions from local data."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE=Path(__file__).resolve().parent


def main():
    rows=json.loads((HERE/'adaptive_budget_states.json').read_text())
    fig,axes=plt.subplots(2,2,figsize=(10.5,6.4),sharex=True,sharey=True,
                          constrained_layout=True)
    for segment,ax in enumerate(axes.flat):
        selected=sorted((r for r in rows if r['segment']==segment),key=lambda r:r['round'])
        rounds=[r['round'] for r in selected]
        ax.plot(rounds,[r['capacity'] for r in selected],'-o',lw=1.8,ms=3.5,
                color='#2166ac',label='Adaptive capacity')
        ax.plot(rounds,[r['submitted'] for r in selected],'-s',lw=1.8,ms=3.5,
                color='#e08214',label='Actually submitted')
        ax.set_title(f'Verify source S{segment}')
        ax.set_xlabel('Profile round')
        ax.set_ylabel('Experts per boundary')
        ax.set_ylim(0,32)
        ax.grid(axis='y',alpha=.18)
        ax.spines[['top','right']].set_visible(False)
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='outside lower center',ncol=2,frameon=False)
    fig.suptitle('Adaptive verify budget under fixed K=4 (Nsight diagnostic)',
                 fontsize=13,fontweight='bold')
    for extension in ('png','pdf','svg'):
        fig.savefig(HERE/f'adaptive_budget_evolution.{extension}',dpi=220)
    plt.close(fig)


if __name__=='__main__':
    main()
