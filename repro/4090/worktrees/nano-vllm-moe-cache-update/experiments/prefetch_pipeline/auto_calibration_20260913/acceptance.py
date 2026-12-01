"""Recover per-round acceptance and select illustrative pairs from saved traces.

Read-only with respect to original measurements: no model run and no GPU use.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sqlite3
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from analyze import LANES, COLORS, merge, clip, duration


def save(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False)+'\n')


def csv_write(path, rows):
    with path.open('w', newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)


def read_db(path):
    db=sqlite3.connect(f'file:{path.resolve()}?mode=ro',uri=True)
    db.row_factory=sqlite3.Row
    return db


def reconstruct(source, mode, summary):
    result=json.loads((source/f'{mode}.json').read_text())
    rounds=result['rounds']
    request=result['requests'][0]
    assert request['ignore_eos'] and request['generated_output_tokens']==64
    prompt=result['prompt_tokens']
    final=prompt+request['generated_token_ids']
    assert len(rounds)==summary['rounds']
    db=read_db(source/f'{mode}.sqlite')
    times={int(r['text'].split('R')[-1]):dict(r) for r in db.execute(
        "SELECT start,end,text FROM NVTX_EVENTS WHERE text LIKE 'round:R%'")}
    db.close()
    rows=[]
    for i,r in enumerate(rounds):
        assert r['round']==i
        k=r['draft_count']
        before=r['context_token_ids'][:-k] if k else r['context_token_ids'][:]
        drafts=r['context_token_ids'][len(before):]
        if i+1<len(rounds):
            next_round=rounds[i+1]; next_k=next_round['draft_count']
            after=next_round['context_token_ids'][:-next_k] if next_k else next_round['context_token_ids'][:]
        else:
            after=final
        assert before==final[:len(before)] and after==final[:len(after)]
        assert after[:len(before)]==before
        assert k==min(4,len(final)-len(before)-1)
        added=len(after)-len(before)
        accepted=added-1  # Engine commits base + accepted_draft + [next_token].
        assert 0<=accepted<=k
        assert after[len(before):len(before)+accepted]==drafts[:accepted]
        assert r['verify_tokens']==k+1
        v=next(x for x in summary['phase_rows'] if x['round']==i and x['phase']=='verify')
        t=times[i]
        rows.append(dict(mode=mode,round=i,draft_count=k,verify_tokens=k+1,bucket=r['bucket'],
            tail=r['tail'],context_length_before=len(before),completion_before=len(before)-len(prompt),
            context_length_after=len(after),completion_after=len(after)-len(prompt),
            accepted_draft_tokens=accepted,rejected_draft_tokens=k-accepted,
            verify_next_token_count=1,new_output_tokens=added,
            acceptance_fraction=accepted/k if k else None,
            round_ms=(t['end']-t['start'])/1e6,verify_ms=v['elapsed_ms'],
            verify_cpu_ms=v['cpu_busy_ms'],verify_cpu_result_sync_ms=v['cpu_result_sync_busy_ms'],
            verify_h2d_ms=v['h2d_busy_ms'],verify_d2h_ms=v['d2h_busy_ms'],
            round_ms_per_new_output_token=(t['end']-t['start'])/1e6/added,
            context_sha256=hashlib.sha256(json.dumps(before,separators=(',',':')).encode()).hexdigest(),
            accepted_token_ids=drafts[:accepted],next_token_id=after[-1],
            acceptance_source='reconstructed_from_saved_token_snapshots'))
    assert rows[0]['completion_before']==1  # One prefill token, then decode.
    assert sum(r['new_output_tokens'] for r in rows)+1==64
    assert sum(r['accepted_draft_tokens'] for r in rows)+len(rows)+1==64
    total_drafted=sum(r['draft_count'] for r in rows)
    total_accepted=sum(r['accepted_draft_tokens'] for r in rows)
    return rows,dict(rounds=len(rows),drafted_tokens=total_drafted,accepted_draft_tokens=total_accepted,
        verify_next_tokens=len(rows),prefill_output_tokens=1,final_output_tokens=64,
        acceptance_fraction=total_accepted/total_drafted,
        mean_accepted_draft_tokens_per_round=total_accepted/len(rows),
        all_token_prefix_and_budget_checks_passed=True)


def candidates(data):
    # Exclude profiler's first round and budget-limited tails from selection.
    out=[]
    for off in data['off']:
        for on in data['on']:
            if off['round']==0 or on['round']==0 or off['draft_count']!=4 or on['draft_count']!=4:
                continue
            out.append(dict(off_round=off['round'],on_round=on['round'],
                same_round_index=off['round']==on['round'],
                same_accepted_count=off['accepted_draft_tokens']==on['accepted_draft_tokens'],
                identical_start_context=off['context_sha256']==on['context_sha256'],
                off_accepted=off['accepted_draft_tokens'],on_accepted=on['accepted_draft_tokens'],
                off_new_tokens=off['new_output_tokens'],on_new_tokens=on['new_output_tokens'],
                off_context_length=off['context_length_before'],on_context_length=on['context_length_before'],
                off_round_ms=off['round_ms'],on_round_ms=on['round_ms'],
                off_verify_ms=off['verify_ms'],on_verify_ms=on['verify_ms'],
                off_cpu_ms=off['verify_cpu_ms'],on_cpu_ms=on['verify_cpu_ms'],
                off_sync_ms=off['verify_cpu_result_sync_ms'],on_sync_ms=on['verify_cpu_result_sync_ms'],
                verify_saving_ms=off['verify_ms']-on['verify_ms'],
                verify_reduction_pct=100*(1-on['verify_ms']/off['verify_ms']),
                round_reduction_pct=100*(1-on['round_ms']/off['round_ms']),
                cpu_reduction_pct=100*(1-on['verify_cpu_ms']/off['verify_cpu_ms'])))
    return sorted(out,key=lambda r:r['verify_saving_ms'],reverse=True)


def window_activities(source,mode,round_id,scope):
    db=read_db(source/f'{mode}.sqlite')
    pattern=f'round:R{round_id}' if scope=='round' else f'phase:verify:R{round_id}:B5'
    window=db.execute('SELECT start,end FROM NVTX_EVENTS WHERE text=?',(pattern,)).fetchone()
    assert window
    a,b=window
    intervals={lane:[] for lane in LANES}
    for r in db.execute('SELECT start,end FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE start<? AND end>?',(b,a)):
        intervals['GPU'].append(tuple(r))
    for r in db.execute('SELECT start,end,copyKind FROM CUPTI_ACTIVITY_KIND_MEMCPY WHERE start<? AND end>? AND copyKind IN (1,2)',(b,a)):
        intervals[{1:'H2D',2:'D2H'}[r['copyKind']]].append((r['start'],r['end']))
    for r in db.execute("SELECT start,end,text FROM NVTX_EVENTS WHERE start<? AND end>? AND text LIKE 'cpu_%'",(b,a)):
        name=r['text']
        if name.startswith('cpu_expert:') and int(name.split(':R')[-1])>0: lane='CPU'
        elif name.startswith('cpu_queue:'): lane='CPU queue'
        elif name.startswith('cpu_result_sync:'): lane='CPU result sync'
        else: continue
        intervals[lane].append((r['start'],r['end']))
    origin=db.execute("SELECT start FROM NVTX_EVENTS WHERE text='round:R0'").fetchone()[0]
    db.close()
    return a,b,origin,{lane:clip(rows,a,b) for lane,rows in intervals.items()}


def plot_pair(source,output,summary,rows,pair,stem,scope='verify'):
    import matplotlib.pyplot as plt
    windows={mode:window_activities(source,mode,pair[f'{mode}_round'],scope) for mode in ('off','on')}
    width=max((b-a)/1e6 for a,b,_,_ in windows.values())
    fig,axes=plt.subplots(2,1,figsize=(16,7.8))
    for ax,mode in zip(axes,('off','on')):
        r=rows[mode][pair[f'{mode}_round']]
        a,b,origin,intervals=windows[mode]
        for i,lane in enumerate(LANES):
            y=5-i
            ax.broken_barh([(0,(b-a)/1e6)],(y-.32,.64),facecolors='#f0f1f3',linewidth=0)
            ax.broken_barh([((start-a)/1e6,(end-start)/1e6) for start,end in intervals[lane]],
                          (y-.32,.64),facecolors=COLORS[lane],linewidth=0)
            ax.text(1.005,y,f'{duration(intervals[lane])/1e6:.2f} ms',transform=ax.get_yaxis_transform(),fontsize=9,va='center')
        for s in summary[mode]['segment_rows']:
            if s['round']!=r['round'] or scope=='verify' and s['phase']!='verify': continue
            x=(s['start_ms']*1e6+origin-a)/1e6
            end=(s['end_ms']*1e6+origin-a)/1e6
            ax.axvline(x,color='#b7bcc3',lw=.5,zorder=0)
            label=f'V S{s["segment"]}' if s['phase']=='verify' else f'D{s["draft"]} S{s["segment"]}'
            ax.text((x+end)/2,5.62,label,ha='center',va='bottom',fontsize=7,rotation=45 if scope=='round' else 0)
        ax.set_yticks(range(5,-1,-1),['GPU kernels','PCIe H2D','PCIe D2H','CPU experts','CPU queue','CPU result sync'])
        ax.set_xlim(0,width*1.015);ax.set_ylim(-.6,6.5)
        ax.set_title(f'{mode.upper()} round {r["round"]} | {scope} {(b-a)/1e6:.2f} ms | '
                     f'accepted {r["accepted_draft_tokens"]}/4 draft + 1 verify token = {r["new_output_tokens"]} new tokens',
                     loc='left',fontsize=12,fontweight='bold')
        ax.grid(axis='x',alpha=.15);ax.set_xlabel('Time from window start (ms)')
    detail='same round index' if pair['same_round_index'] else 'different round indices'
    if pair['identical_start_context']: detail+='; identical committed start context'
    elif pair['same_accepted_count']: detail+='; same accepted count, different contexts'
    else: detail+='; different contexts and accepted counts'
    fig.suptitle(f'Qwen3-30B-A3B · fixed K=4 · {detail}',fontsize=13,fontweight='bold')
    fig.text(.01,.014,'Selected after inspecting all full K=4 rounds (excluding round 0 and tails). '
             'CPU computation excludes queue / result sync. Gray = no activity. Profiling adds overhead.',fontsize=9)
    fig.tight_layout(rect=(0,.05,.95,.95),h_pad=1.5)
    for ext in ('png','pdf','svg'):fig.savefig(output/f'{stem}.{ext}',dpi=190)
    plt.close(fig)


def plot_acceptance(output,data):
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(3,1,figsize=(13,9),sharex=True)
    for mode,color,offset in [('off','#75869a',-.18),('on','#26905b',.18)]:
        rows=data[mode];x=[r['round'] for r in rows]
        axes[0].plot(x,[r['verify_ms'] for r in rows],'.-',color=color,label=mode.upper())
        axes[1].plot(x,[r['verify_cpu_ms'] for r in rows],'.-',color=color,label=mode.upper())
        axes[2].bar([i+offset for i in x],[r['accepted_draft_tokens'] for r in rows],width=.34,color=color,label=mode.upper())
        for r in rows:
            axes[2].text(r['round']+offset,r['accepted_draft_tokens']+.08,str(r['accepted_draft_tokens']),ha='center',fontsize=8,color=color)
            if r['tail']:
                for ax in axes[:2]: ax.scatter([r['round']],[r['verify_ms'] if ax is axes[0] else r['verify_cpu_ms']],marker='s',s=55,facecolors='none',edgecolors=color)
                axes[2].text(r['round']+offset,4.75,f'K={r["draft_count"]}',ha='center',fontsize=7,color=color,rotation=90)
    axes[0].set_ylabel('Verify elapsed (ms)');axes[1].set_ylabel('CPU expert body (ms)')
    axes[2].set_ylabel('Accepted draft tokens');axes[2].set_ylim(0,5.9)
    for ax in axes:ax.grid(axis='y',alpha=.15);ax.legend(loc='upper center',ncol=2,frameon=False)
    axes[2].set_xticks(range(max(len(r) for r in data.values())));axes[2].set_xlabel('Round index (zero-based; same index does not imply same context)')
    fig.suptitle('Every recorded round: verify latency, CPU computation and recovered acceptance',fontweight='bold')
    fig.text(.015,.018,'Acceptance recovered from stored token snapshots and validated token by token. '
             'New output tokens = accepted drafts + 1 verify token. Squares mark budget-limited tails.',fontsize=9)
    fig.tight_layout(rect=(0,.06,1,.95))
    for ext in ('png','pdf','svg'):fig.savefig(output/f'round_acceptance.{ext}',dpi=190)
    plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,default=HERE.parent/'results_with_wait')
    p.add_argument('--output',type=Path,default=HERE/'results')
    args=p.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    summary=json.loads((args.source/'summary.json').read_text())
    data={};totals={}
    for mode in ('off','on'):
        data[mode],totals[mode]=reconstruct(args.source,mode,summary[mode])
        csv_write(args.output/f'{mode}_round_acceptance.csv',data[mode])
    pairs=candidates(data)
    csv_write(args.output/'all_full_k4_pairs.csv',pairs)
    selections=dict(
        largest_same_round_verify_gap=next(r for r in pairs if r['same_round_index']),
        largest_same_accepted_verify_gap=next(r for r in pairs if r['same_accepted_count']),
        largest_all_accepted_verify_gap=next(r for r in pairs if r['off_accepted']==4 and r['on_accepted']==4),
        largest_identical_context_verify_gap=next(r for r in pairs if r['identical_start_context']))
    original={mode:json.loads((args.source/f'{mode}.json').read_text()) for mode in ('off','on')}
    save(args.output/'acceptance.json',dict(totals=totals,rounds=data,
        off_on_final_output_identical=original['off']['requests'][0]['generated_token_ids']==original['on']['requests'][0]['generated_token_ids'],
        method='Committed length after - committed length before - 1; accepted prefix checked token by token against proposed drafts. No EOS stop; K already clipped to reserve one verify token.',
        source_recording='Original profiler did not export accepted_draft_tokens explicitly; reconstructed exactly for these saved requests.'))
    save(args.output/'selected_pairs.json',selections)
    import matplotlib
    matplotlib.use('Agg')
    matplotlib.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none'})
    for name,pair in selections.items():
        plot_pair(args.source,args.output,summary,data,pair,name,'verify')
    plot_pair(args.source,args.output,summary,data,selections['largest_same_round_verify_gap'],'largest_same_round_full','round')
    plot_acceptance(args.output,data)
    print(json.dumps(dict(totals=totals,selections=selections),indent=2))


if __name__=='__main__':main()
