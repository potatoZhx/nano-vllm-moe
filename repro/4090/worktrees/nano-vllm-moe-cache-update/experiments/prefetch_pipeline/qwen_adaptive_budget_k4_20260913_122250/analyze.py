"""Extract actual device activities/native CPU bodies and plot fixed-K=4 traces."""
import argparse
from bisect import bisect_right
from collections import defaultdict
import csv
import gzip
import json
from pathlib import Path
import re
import sqlite3

LANES = ['GPU', 'H2D', 'D2H', 'CPU', 'CPU queue', 'CPU result sync']
COLORS = dict(zip(LANES, ['#2769b0', '#ef9737', '#9461b7', '#26905b', '#c75a5a', '#b0904a']))


def merge(intervals):
    result = []
    for start, end in sorted(intervals):
        if end <= start:
            continue
        if result and start <= result[-1][1]:
            result[-1][1] = max(result[-1][1], end)
        else:
            result.append([start, end])
    return result


def clip(intervals, start, end):
    return merge((max(a, start), min(b, end)) for a, b in intervals if a < end and b > start)


def duration(intervals):
    return sum(b-a for a, b in merge(intervals))


def complement(intervals, start, end):
    out, cursor = [], start
    for a, b in clip(intervals, start, end):
        if a > cursor:
            out.append([cursor, a])
        cursor = b
    if cursor < end:
        out.append([cursor, end])
    return out


def overlap_duration(left, right):
    left, right = merge(left), merge(right)
    i = j = 0
    total = 0
    while i < len(left) and j < len(right):
        a, b = left[i]; c, d = right[j]
        total += max(0, min(b, d)-max(a, c))
        if b < d: i += 1
        else: j += 1
    return total


def csv_write(path, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader(); writer.writerows(rows)


def extract(directory, mode):
    db = sqlite3.connect(directory / f'{mode}.sqlite')
    db.row_factory = sqlite3.Row
    names = dict(db.execute('SELECT id,value FROM StringIds'))
    nvtx = [dict(r) for r in db.execute('SELECT * FROM NVTX_EVENTS WHERE end IS NOT NULL')]
    for r in nvtx:
        r['name'] = r['text'] or names.get(r['textId'], '')
    rounds = sorted([r for r in nvtx if r['name'].startswith('round:')], key=lambda r:r['start'])
    phases = sorted([r for r in nvtx if r['name'].startswith('phase:')], key=lambda r:r['start'])
    graph_ranges = sorted([r for r in nvtx if r['name'].startswith('graph:')], key=lambda r:r['start'])
    assert rounds and phases and graph_ranges, 'Missing experiment NVTX ranges'
    origin = rounds[0]['start']
    stop = max(r['end'] for r in rounds)
    phase_starts = [r['start'] for r in phases]
    graph_starts = [r['start'] for r in graph_ranges]
    for graph in graph_ranges:
        parent = phases[bisect_right(phase_starts, graph['start'])-1]
        assert parent['start'] <= graph['start'] <= graph['end'] <= parent['end']
        m = re.fullmatch(r'graph:(draft|verify):B(\d+):S(\d+):L(\d+)-(\d+)', graph['name'])
        phase, bucket, segment, lo, hi = m.groups()
        round_id = int(re.search(r':R(\d+)', parent['name'])[1])
        draft_id = int(re.search(r':D(\d+)', parent['name'])[1]) if phase == 'draft' else 0
        graph.update(phase=phase, bucket=int(bucket), segment=int(segment),
                     layer_start=int(lo), layer_end=int(hi), round=round_id, draft=draft_id,
                     uid=f'R{round_id}:{phase}:D{draft_id}:S{segment}')
    runtime = [dict(r) for r in db.execute('SELECT * FROM CUPTI_ACTIVITY_KIND_RUNTIME')]
    graph_by_corr = {}
    for r in runtime:
        name = names[r['nameId']]
        if 'GraphLaunch' not in name:
            continue
        i = bisect_right(graph_starts, r['start'])-1
        if i >= 0:
            graph = graph_ranges[i]
            if r['end'] <= graph['end'] and r['globalTid'] == graph['globalTid']:
                graph_by_corr[r['correlationId']] = graph
    assert len(graph_by_corr) == len(graph_ranges), (len(graph_by_corr), len(graph_ranges))
    activities = []
    def device_rows(table, kind):
        if not db.execute("SELECT 1 FROM sqlite_master WHERE name=?", (table,)).fetchone():
            return
        for r in db.execute(f'SELECT * FROM {table}'):
            r = dict(r)
            if r['end'] <= origin or r['start'] >= stop:
                continue
            lane = kind
            if kind == 'copy':
                lane = {1:'H2D', 2:'D2H', 8:'D2D'}.get(r['copyKind'], f'copyKind{r["copyKind"]}')
            graph = graph_by_corr.get(r['correlationId'])
            name = names[r['demangledName']] if lane == 'GPU' else lane
            activities.append(dict(start=r['start'], end=r['end'], lane=lane, name=name,
                stream=r['streamId'], correlation=r['correlationId'],
                graph_node=r.get('graphNodeId'), bytes=r.get('bytes',0),
                uid=graph['uid'] if graph else ''))
    device_rows('CUPTI_ACTIVITY_KIND_KERNEL', 'GPU')
    device_rows('CUPTI_ACTIVITY_KIND_MEMCPY', 'copy')
    device_rows('CUPTI_ACTIVITY_KIND_MEMSET', 'memset')
    graph_activities = defaultdict(list)
    for r in activities:
        if r['uid']:
            graph_activities[r['uid']].append(r)
    segments = []
    for graph in graph_ranges:
        rows = graph_activities[graph['uid']]
        assert rows and any(r['lane']=='GPU' for r in rows), graph['uid']
        segments.append({k:graph[k] for k in ('uid','round','phase','draft','bucket','segment','layer_start','layer_end')} |
            dict(start=min(r['start'] for r in rows), end=max(r['end'] for r in rows),
                 host_enqueue_start=graph['start'], host_enqueue_end=graph['end']))
    segments.sort(key=lambda r:r['start'])
    seg_starts = [s['start'] for s in segments]
    for r in nvtx:
        name = r['name']
        if not name.startswith(('cpu_expert:', 'cpu_queue:', 'cpu_result_sync:')) or r['end'] <= origin or r['start'] >= stop:
            continue
        layer = int(re.search(r':L(\d+)',name)[1])
        if name.startswith('cpu_expert:'):
            batch = int(re.search(r':B(\d+)',name)[1])
            routes = int(re.search(r':R(\d+)',name)[1])
            lane = 'CPU' if routes else 'CPU empty'
        else:
            batch = routes = 0
            lane = 'CPU queue' if name.startswith('cpu_queue:') else 'CPU result sync'
        i = bisect_right(seg_starts, r['start'])-1
        segment = segments[i] if i >= 0 else None
        assert segment and segment['start'] <= r['start'] <= r['end'] <= segment['end'], (name, r, segment)
        assert segment['layer_start'] <= layer < segment['layer_end'], (name,segment)
        activities.append(dict(start=r['start'],end=r['end'],lane=lane,name=name,
            layer=layer,batch=batch,routes=routes,uid=segment['uid'],thread=r['globalTid']))
    intervals = {lane:merge((r['start'],r['end']) for r in activities if r['lane']==lane)
                 for lane in LANES+['CPU empty','D2D','memset']}
    by_uid = defaultdict(list)
    for r in activities:
        if r['uid']: by_uid[r['uid']].append(r)
    gap_rows, segment_rows, boundary_rows = [], [], []
    previous_end = origin
    previous_uid = 'decode_start'
    for seg in segments:
        a,b = seg['start'],seg['end']
        own = by_uid[seg['uid']]
        cpu = [r for r in own if r['lane'] in ('CPU','CPU empty')]
        # Default draft has no CPU expert graph bodies; verify must cover every layer.
        if seg['phase'] == 'verify':
            assert sorted(r['layer'] for r in cpu) == list(range(seg['layer_start'],seg['layer_end'])), seg
            assert all(r['batch']==seg['bucket'] for r in cpu)
        row = {k:v for k,v in seg.items() if k not in ('start','end','host_enqueue_start','host_enqueue_end')}
        row.update(mode=mode,start_ms=(a-origin)/1e6,end_ms=(b-origin)/1e6,
            elapsed_ms=(b-a)/1e6, gap_before_ms=max(0,a-previous_end)/1e6,
            host_enqueue_ms=(seg['host_enqueue_end']-seg['host_enqueue_start'])/1e6,
            cpu_routes=sum(r['routes'] for r in cpu), cpu_calls=len(cpu))
        if a > previous_end:
            boundary_rows.append(dict(mode=mode,from_segment=previous_uid,to_segment=seg['uid'],
                start_ms=(previous_end-origin)/1e6,end_ms=(a-origin)/1e6,duration_ms=(a-previous_end)/1e6))
        for lane in intervals:
            key=lane.lower().replace(' ','_')
            active=clip(intervals[lane],a,b)
            row[key+'_busy_ms']=duration(active)/1e6
            row[key+'_idle_ms']=(b-a-duration(active))/1e6
            if lane in LANES:
                for x,y in complement(active,a,b):
                    gap_rows.append(dict(mode=mode,uid=seg['uid'],round=seg['round'],phase=seg['phase'],
                        draft=seg['draft'],segment=seg['segment'],lane=lane,
                        start_ms=(x-origin)/1e6,end_ms=(y-origin)/1e6,duration_ms=(y-x)/1e6,
                        meaning='No activity on this resource; cause not inferred'))
        row['gpu_idle_overlapping_cpu_ms']=overlap_duration(complement(intervals['GPU'],a,b),intervals['CPU'])/1e6
        for lane in ('H2D','D2H'):
            row[lane.lower()+'_graph_bytes']=sum(r.get('bytes',0) for r in own if r['lane']==lane)
        segment_rows.append(row)
        previous_end=b
        previous_uid=seg['uid']
    cpu_rows=[dict(mode=mode,uid=r['uid'],layer=r['layer'],batch=r['batch'],routes=r['routes'],
        start_ms=(r['start']-origin)/1e6,end_ms=(r['end']-origin)/1e6,duration_ms=(r['end']-r['start'])/1e6)
        for r in activities if r['lane'] in ('CPU','CPU empty')]
    csv_write(directory/f'{mode}_segments.csv',segment_rows)
    csv_write(directory/f'{mode}_gaps.csv',gap_rows)
    csv_write(directory/f'{mode}_gaps_ge_50us.csv',[r for r in gap_rows if r['duration_ms']>=.05])
    csv_write(directory/f'{mode}_segment_boundary_gaps.csv',boundary_rows)
    csv_write(directory/f'{mode}_cpu_layers.csv',cpu_rows)
    phase_rows=[]
    for p in phases:
        a,b=p['start'],p['end']
        phase=p['name'].split(':')[1]
        round_id=int(re.search(r':R(\d+)',p['name'])[1])
        phase_rows.append(dict(mode=mode,phase=phase,round=round_id,name=p['name'],
            start_ms=(a-origin)/1e6,end_ms=(b-origin)/1e6,elapsed_ms=(b-a)/1e6,
            **{lane.lower().replace(' ','_')+'_busy_ms':duration(clip(intervals[lane],a,b))/1e6 for lane in intervals}))
    csv_write(directory/f'{mode}_phases.csv',phase_rows)
    # A compact Chrome/Perfetto-compatible trace keeps native and device clocks
    # on the exact same Nsight timeline. Full stream/host details remain in nsys.
    chrome=[]
    all_lanes=LANES+['CPU empty','D2D','memset','Segments','Phases','Rounds']
    for tid,lane in enumerate(all_lanes):
        chrome.append(dict(ph='M',name='thread_name',pid=1,tid=tid,args={'name':lane}))
        chrome.append(dict(ph='M',name='thread_sort_index',pid=1,tid=tid,args={'sort_index':tid}))
    def add_trace(r,lane,name):
        chrome.append(dict(ph='X',name=name,cat=lane,pid=1,tid=all_lanes.index(lane),
            ts=(r['start']-origin)/1e3,dur=(r['end']-r['start'])/1e3,
            args={k:v for k,v in r.items() if k not in ('start','end','name')}))
    for r in activities:
        if r['lane'] in all_lanes: add_trace(r,r['lane'],r['name'])
    for r in segments: add_trace(r,'Segments',r['uid'])
    for r in phases: add_trace(r,'Phases',r['name'])
    for r in rounds: add_trace(r,'Rounds',r['name'])
    with gzip.open(directory/f'{mode}.timeline.json.gz','wt') as f:
        json.dump({'traceEvents':chrome,'displayTimeUnit':'ms'},f,separators=(',',':'))
    summary=dict(mode=mode,decode_profile_ms=(stop-origin)/1e6,rounds=len(rounds),segments=len(segments),
        activity_counts={lane:sum(r['lane']==lane for r in activities) for lane in intervals},
        native_cpu_routes=sum(r.get('routes',0) for r in activities if r['lane'] in ('CPU','CPU empty')),
        segment_rows=segment_rows,phase_rows=phase_rows)
    for phase in ('draft','verify'):
        rows=[r for r in phase_rows if r['phase']==phase]
        summary[phase]={'calls':len(rows),'wall_ms':sum(r['elapsed_ms'] for r in rows),
            **{lane.lower().replace(' ','_')+'_busy_ms':sum(r[lane.lower().replace(' ','_')+'_busy_ms'] for r in rows) for lane in intervals}}
    assert all(summary['activity_counts'][lane] > 0 for lane in LANES)
    db.close()
    return dict(summary=summary,origin=origin,stop=stop,activities=activities,intervals=intervals,
                segments=segments,phases=phases,rounds=rounds,gaps=gap_rows)


def plot_pair(directory, data, kind, round_id=2, segment_id=0):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,
                          'savefig.dpi':190,'svg.fonttype':'none'})
    fig, axes=plt.subplots(2,1,figsize=(16,7.8))
    max_width=0
    windows=[]
    for mode in ('off','on'):
        d=data[mode]
        if kind=='decode': a,b=d['origin'],d['stop']
        elif kind=='round':
            r=next(r for r in d['rounds'] if r['name']==f'round:R{round_id}')
            a,b=r['start'],r['end']
        else:
            r=next(r for r in d['segments'] if r['round']==round_id and r['phase']=='verify' and r['segment']==segment_id)
            a,b=r['start'],r['end']
        windows.append((a,b)); max_width=max(max_width,(b-a)/1e6)
    for ax,mode,(a,b) in zip(axes,('off','on'),windows):
        d=data[mode]
        for i,lane in enumerate(LANES):
            y=len(LANES)-1-i
            ax.broken_barh([(0,(b-a)/1e6)],(y-.32,.64),facecolors='#f0f1f3',linewidth=0)
            ints=clip(d['intervals'][lane],a,b)
            ax.broken_barh([((x-a)/1e6,(y1-x)/1e6) for x,y1 in ints],(y-.32,.64),
                          facecolors=COLORS[lane],linewidth=0,rasterized=(kind=='decode'))
            busy=duration(ints)/1e6
            ax.text(1.005,y,f'{busy:.2f} ms',transform=ax.get_yaxis_transform(),fontsize=9,va='center')
        selected=[s for s in d['segments'] if s['end']>a and s['start']<b]
        if kind!='decode':
            for s in selected:
                x=(max(a,s['start'])-a)/1e6; end=(min(b,s['end'])-a)/1e6
                ax.axvline(x,color='#b7bcc3',lw=.55,zorder=0)
                if kind=='round':
                    name=f'D{s["draft"]} S{s["segment"]}' if s['phase']=='draft' else f'V S{s["segment"]}'
                    ax.text((x+end)/2,5.66,name,ha='center',va='bottom',fontsize=7,rotation=45)
        if kind=='segment':
            cpu=[r for r in d['activities'] if r['lane'] in ('CPU','CPU empty') and a<=r['start']<b]
            for r in cpu:
                ax.text(((r['start']+r['end'])/2-a)/1e6,2.4,f'L{r["layer"]}\n{(r["end"]-r["start"])/1e6:.2f}',
                        ha='center',va='bottom',fontsize=7)
            gaps=complement(d['intervals']['GPU'],a,b)
            for x,y in sorted(gaps,key=lambda g:g[1]-g[0],reverse=True)[:3]:
                ax.annotate(f'{(y-x)/1e6:.2f} ms gap',xy=((x+y)/2/1e6-a/1e6,5),
                    xytext=((x+y)/2/1e6-a/1e6,5.7),ha='center',fontsize=8,
                    arrowprops=dict(arrowstyle='-',color='#666'))
        ax.set_yticks(list(range(5,-1,-1)),['GPU kernels','PCIe H2D','PCIe D2H','CPU experts','CPU queue','CPU result sync'])
        ax.set_ylim(-.6,6.5); ax.set_xlim(0,max_width*1.015)
        ax.set_title(f'Prefetch {mode.upper()}  |  window {(b-a)/1e6:.2f} ms',loc='left',fontweight='bold')
        ax.set_xlabel('Time from window start (ms)'); ax.grid(axis='x',alpha=.15)
    label={'decode':'Full decode, first request (64 output tokens)',
           'round':f'Round {round_id} (zero-based): four draft steps + verify',
           'segment':f'Round {round_id}, verify segment {segment_id} (layers 0–11)'}[kind]
    fig.suptitle(f'Qwen3-30B-A3B · fixed K=4 · {label}',fontsize=14,fontweight='bold')
    fig.text(.01,.014,'Bars: actual kernels / DMA / native expert forward bodies. Gray: resource inactivity (cause not inferred). '
             'Queue / result sync are separate from CPU compute. Right: union time. Profiling adds overhead.',fontsize=9)
    fig.tight_layout(rect=(0,.05,.95,.95),h_pad=1.5)
    stem={'decode':'decode_overview','round':f'round_{round_id:02d}_off_on','segment':f'verify_segment_{segment_id}_round_{round_id:02d}'}[kind]
    for extension in ('png','pdf','svg'): fig.savefig(directory/f'{stem}.{extension}')
    plt.close(fig)


def plot_segments(directory,data):
    import matplotlib.pyplot as plt
    import numpy as np
    fig,axes=plt.subplots(1,3,figsize=(15,4.5))
    metrics=[('elapsed_ms','Segment elapsed (ms)'),('cpu_busy_ms','CPU expert body (ms)'),
             ('gpu_idle_ms','No GPU kernel active (ms)')]
    agg=[]
    for mode in ('off','on'):
        for segment in range(4):
            rows=[r for r in data[mode]['summary']['segment_rows'] if r['phase']=='verify' and r['bucket']==5 and r['segment']==segment]
            row=dict(mode=mode,segment=segment,full_k4_rounds=len(rows))
            for key,_ in metrics: row[key]=float(np.mean([r[key] for r in rows]))
            row['cpu_routes']=float(np.mean([r['cpu_routes'] for r in rows]))
            agg.append(row)
    for ax,(key,title) in zip(axes,metrics):
        for mode,offset,color in [('off',-.18,'#75869a'),('on',.18,'#26905b')]:
            rows=[r for r in agg if r['mode']==mode]
            ax.bar(np.arange(4)+offset,[r[key] for r in rows],width=.34,color=color,label=mode.upper())
        ax.set_xticks(range(4),['S0\nL0–11','S1\nL12–23','S2\nL24–35','S3\nL36–47'])
        ax.set_title(title); ax.grid(axis='y',alpha=.15); ax.legend(frameon=False)
    fig.suptitle('Verify segments · means over full K=4 rounds · first profiled request',fontweight='bold')
    fig.text(.015,.02,'Bucket=5 only; output-budget tails excluded. GPU inactivity includes copies, CPU dependencies and scheduling gaps; it is not all CPU wait.',fontsize=9)
    fig.tight_layout(rect=(0,.07,1,.94))
    for ext in ('png','pdf','svg'): fig.savefig(directory/f'verify_segment_summary.{ext}',dpi=190)
    plt.close(fig)
    csv_write(directory/'verify_segment_summary.csv',agg)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory',type=Path)
    args=parser.parse_args()
    data={mode:extract(args.directory,mode) for mode in ('off','on')}
    summary={mode:d['summary'] for mode,d in data.items()}
    (args.directory/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    comparison={}
    for mode in ('off','on'):
        rows=[r for r in summary[mode]['segment_rows'] if r['phase']=='verify' and r['bucket']==5]
        n=len(rows)//4
        comparison[mode]={'full_k4_rounds':n,**{key:sum(r[key] for r in rows)/n for key in
            ('cpu_busy_ms','cpu_result_sync_busy_ms','gpu_busy_ms','gpu_idle_ms','elapsed_ms',
             'cpu_routes','h2d_busy_ms','d2h_busy_ms')}}
    comparison['reductions_percent']={key:100*(1-comparison['on'][key]/comparison['off'][key])
        for key in ('cpu_busy_ms','cpu_result_sync_busy_ms','gpu_idle_ms','elapsed_ms','cpu_routes')}
    (args.directory/'full_k4_comparison.json').write_text(json.dumps(comparison,indent=2)+'\n')
    for kind in ('decode','round','segment'): plot_pair(args.directory,data,kind)
    plot_segments(args.directory,data)
    from viewer import write_viewer
    write_viewer(args.directory,data)
    print(json.dumps({mode:{k:v for k,v in d['summary'].items() if k not in ('segment_rows','phase_rows')}
                      for mode,d in data.items()},indent=2))


if __name__=='__main__': main()
