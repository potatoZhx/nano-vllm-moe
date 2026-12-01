"""Independent graph / expert-DMA timeline audit of the diagnostic capture."""
from bisect import bisect_right
from collections import Counter,defaultdict
import json
from pathlib import Path
import sqlite3

from accounting import union,length,overlap,percentiles

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'results/overhead_critical_path_20260921'
FORMAL=OUT/'complete'


def main():
    c=sqlite3.connect(FORMAL/'diagnostic.sqlite');c.row_factory=sqlite3.Row
    tables={r[0] for r in c.execute("select name from sqlite_master where type='table'")}
    strings=dict(c.execute('select id,value from StringIds'))
    nvtx=[dict(r) for r in c.execute('select start,end,text,textId,globalTid from NVTX_EVENTS where end is not null')]
    for r in nvtx:r['text']=r['text'] or strings.get(r['textId'],'')
    runtime={r['correlationId']:dict(r) for r in c.execute('select * from CUPTI_ACTIVITY_KIND_RUNTIME')}
    for r in runtime.values():r['name']=strings[r['nameId']]
    transfers=sorted([r for r in nvtx if r['text'].startswith('oh:') and r['text'].endswith(':transfer_stream_span')],key=lambda r:r['start'])
    launches=sorted([r for r in nvtx if r['text'].startswith(('nano:draft_segment_graph_replay:','nano:verify_segment_graph_replay:','nano:draft_acceptance_tail_graph'))],key=lambda r:r['start'])
    decisions=sorted([r for r in nvtx if r['text'].startswith('oh:') and r['text'].endswith(':decision')],key=lambda r:r['start'])
    assert transfers and launches and decisions
    def containing(ranges,starts,event):
        i=bisect_right(starts,event['start'])-1
        if i>=0:
            r=ranges[i]
            if r['end']>=event['end'] and r['globalTid']==event.get('globalTid'):return r
        return None
    transfer_starts=[r['start'] for r in transfers];launch_starts=[r['start'] for r in launches]
    graphs=[];forward=[];tails=[]
    for raw in c.execute('select * from CUPTI_ACTIVITY_KIND_GRAPH_TRACE'):
        r=dict(raw);api=runtime.get(r['correlationId'])
        if api is None:continue
        host=containing(launches,launch_starts,api)
        if host is None:continue
        label='draft' if 'draft_segment' in host['text'] else 'verify' if 'verify_segment' in host['text'] else 'estimator'
        r['label']=label;r['launch_start']=host['start'];r['launch_end']=host['end']
        graphs.append(r)
        (tails if label=='estimator' else forward).append((r['start'],r['end']))
    copies=[];copy_kinds=Counter()
    for raw in c.execute('select * from CUPTI_ACTIVITY_KIND_MEMCPY'):
        r=dict(raw);api=runtime.get(r['correlationId'])
        if api is None:continue
        host=containing(transfers,transfer_starts,api)
        if host is None:continue
        r['producer']=host['text'];copies.append(r);copy_kinds[r['copyKind']]+=1
    assert copies and graphs
    copy_intervals=[(r['start'],r['end']) for r in copies]
    pure_copy_ns=length(copy_intervals);overlap_ns=overlap(copy_intervals,forward)
    # Host synchronization records remain host API durations, not GPU waits.
    oh=[r for r in nvtx if r['text'].startswith('oh:')]
    request_ranges=sorted([r for r in nvtx if r['text'].startswith('overhead_request:')],key=lambda r:r['start'])
    decode_ranges=[]
    for req in request_ranges:
        spans=[r for r in oh if req['start']<=r['start'] and r['end']<=req['end']]
        assert spans
        decode_ranges.append((min(r['start'] for r in spans),max(r['end'] for r in spans)))
    sync=Counter()
    for r in runtime.values():
        if 'Synchronize' in r['name'] and any(a<=r['start']<b for a,b in decode_ranges):sync[r['name']]+=1
    # The benchmark contains no added device-wide synchronization in decode.
    assert not any('cudaDeviceSynchronize' in k for k in sync),sync
    intervals=[]
    for p in (FORMAL/'4_nsys').glob('intervals_*.json'):intervals+=json.loads(p.read_text())
    recorded_transfers=[r for r in intervals if r['name']=='transfer_stream_span']
    tail_entries=[r for r in intervals if r['name']=='acceptance_gpu']
    assert len(tails)==len(tail_entries),(len(tails),len(tail_entries))
    assert sum(r['bytes'] for r in copies)==sum(r['meta']['bytes'] for r in recorded_transfers)
    bytes_by_producer=Counter()
    for r in copies:bytes_by_producer[r['producer']]+=r['bytes']
    expected_bytes={f"oh:{r['id']}:transfer_stream_span":r['meta']['bytes'] for r in recorded_transfers}
    assert dict(bytes_by_producer)==expected_bytes
    result=dict(expert_h2d_operations=len(copies),expert_h2d_bytes=sum(r['bytes'] for r in copies),copy_kind_counts=dict(copy_kinds),
        transfer_submissions=len(recorded_transfers),expert_dma_union_ms=pure_copy_ns/1e6,
        per_transfer_bytes_match=True,
        expert_dma_forward_graph_overlap_ms=overlap_ns/1e6,
        expert_dma_forward_graph_overlap_pct=overlap_ns/pure_copy_ns*100,
        forward_graph_union_ms=length(forward)/1e6,forward_graphs=len(forward),estimator_graphs=len(tails),
        estimator_graph_ms=percentiles([(b-a)/1e6 for a,b in tails]),
        estimator_event_ms=percentiles([r['gpu_span_ms'] for r in tail_entries]),
        synchronization_api_counts=dict(sync),
        event_probe_count=len(intervals),
        diagnostic_tpot_ms=[json.loads(p.read_text())['tpot_ms'] for p in sorted((FORMAL/'4_nsys').glob('request_*.json'))],
        semantics='Separate 2 x 128-token diagnostic run; excluded from primary statistics. Graph windows include internal dependencies / CPU host nodes and do not mean SM occupancy. Temporal DMA overlap alone does not prove zero slowdown or absence of contention.')
    (OUT/'nsys_analysis.json').write_text(json.dumps(result,indent=2)+'\n')
    render(nvtx,graphs,copies,decisions)
    print(json.dumps(result,indent=2))


def render(nvtx,graphs,copies,decisions):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    start=decisions[len(decisions)//3]['start']-15_000_000;end=start+100_000_000
    colors=dict(decision='#e99524',draft_submit='#3977b5',verify_submit='#38936a',publication='#995cac',metadata='#999999',draft='#3977b5',verify='#38936a',estimator='#e99524',copy='#995cac')
    fig,ax=plt.subplots(figsize=(8,2.6))
    def block(a,b,y,color):
        a=max(a,start);b=min(b,end)
        if b>a:ax.broken_barh([((a-start)/1e6,(b-a)/1e6)],(y,.65),facecolors=color)
    for r in nvtx:
        if not r['text'].startswith('oh:'):continue
        name=r['text'].split(':',2)[2]
        if name in ['decision','draft_submit','verify_submit','publication']:block(r['start'],r['end'],2,colors[name])
    for r in graphs:block(r['start'],r['end'],1,colors[r['label']])
    for r in copies:block(r['start'],r['end'],0,colors['copy'])
    ax.set_xlim(0,100);ax.set_ylim(-.15,3)
    ax.set_yticks([.325,1.325,2.325],['Expert H2D','Forward / estimator graphs','Foreground scopes'])
    ax.set_xlabel('Time within a 100 ms diagnostic window (ms)')
    ax.grid(axis='x',alpha=.2)
    handles=[mpatches.Patch(color=colors[k],label=v) for k,v in [('draft','Draft'),('verify','Verify'),('decision','Decision / estimator'),('publication','Publication / H2D')]]
    ax.legend(handles=handles,loc='upper center',bbox_to_anchor=(.5,1.23),ncol=4,frameon=False,fontsize=8)
    fig.tight_layout();fig.savefig(OUT/'timeline.pdf');fig.savefig(OUT/'timeline.png',dpi=180);plt.close(fig)


if __name__=='__main__':main()
