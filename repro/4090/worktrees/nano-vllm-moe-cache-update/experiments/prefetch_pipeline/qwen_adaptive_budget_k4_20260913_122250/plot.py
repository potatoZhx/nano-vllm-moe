"""Correct phase windows, split H2D sources, preserve real event widths and gaps."""
from collections import defaultdict
import argparse
import csv
import gzip
import json
from pathlib import Path
import re
import sqlite3
import sys

HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE.parent))
from analyze import clip, complement, csv_write, duration

LANES = ['Host graph API', 'Host weight-copy API', 'Host metadata hook/offload',
         'Host metadata process', 'GPU kernels', 'H2D weights', 'H2D other',
         'D2H', 'CPU experts', 'CPU queue', 'CPU result sync', 'D2D weights', 'D2D other', 'GPU mapped read', 'Host publication']
COLORS = ['#596882', '#b18444', '#879ab4', '#8a91a0', '#2769b0', '#e88a2e',
          '#bc6632', '#9461b7', '#26905b', '#c75a5a', '#b0904a', '#46a6a6', '#8cb3be', '#d072a3', '#8f7089']
SEG_COLORS = ['#3978b8', '#16a6b3', '#55a463', '#9565b5']


def load(folder, mode, label, diagnostic=False):
    summary = json.loads((folder/'summary.json').read_text())[mode]
    raw = json.load(gzip.open(folder/f'{mode}.timeline.json.gz','rt'))['traceEvents']
    db = sqlite3.connect(f'file:{folder/f"{mode}.sqlite"}?mode=ro', uri=True)
    db.row_factory = sqlite3.Row
    origin = db.execute("SELECT start FROM NVTX_EVENTS WHERE text='round:R0'").fetchone()[0]
    events, segments, phases, rounds = [], [], [], []
    dma = {}; commits = {}
    batches = []
    if diagnostic:
        with (folder/'prefetch_dma.csv').open() as f:
            dma = {int(r['correlation']):r for r in csv.DictReader(f)}
        with (folder/'weight_d2d.csv').open() as f:
            commits = {int(r['correlation']):r for r in csv.DictReader(f)}
        batches = [r for r in json.loads((folder/'attributed_records.json').read_text()) if r['kind']=='batch']
    def add(a,b,lane,name,**kwargs):
        events.append(dict(a=a,b=b,lane=lane,name=name,**kwargs))
    for r in raw:
        if r['ph']!='X': continue
        a,b=r['ts']/1000,(r['ts']+r['dur'])/1000
        cat = r['cat']
        if cat=='Segments':
            s = dict(r['args'], a=a, b=b, name=r['name'])
            segments.append(s)
            add((s['host_enqueue_start']-origin)/1e6,(s['host_enqueue_end']-origin)/1e6,
                'Host graph API',r['name']+' graph.replay (host submission)')
        elif cat in ('Rounds','Phases'):
            row = dict(a=a,b=b,name=r['name'],round=int(re.search(r':R(\d+)',r['name'])[1]))
            if cat=='Phases':
                row.update(phase=r['name'].split(':')[1],draft=int(re.search(r':D(\d+)',r['name'])[1]) if ':D' in r['name'] else 0)
                phases.append(row)
            else: rounds.append(row)
        elif cat in ('GPU','H2D','D2H','D2D','CPU','CPU queue','CPU result sync'):
            args=r['args']; info=dma.get(args.get('correlation')) if cat=='H2D' else commits.get(args.get('correlation')) if cat=='D2D' else None
            if cat=='H2D':
                weight=args.get('bytes') in (3145728,6291456,9437184)
                lane='H2D weights' if weight else 'H2D other'
                name=f'{args.get("bytes",0)} bytes; stream {args.get("stream")}; graph {args.get("uid") or "none"}'
                if info:
                    name=(f'batch {info["batch_id"]} {info["source"]} from R{info["source_round"]} D{info["source_draft"]}'
                          f' -> target S{info["target_segment"]}, L{info["layer"]} E{info["expert"]}; '+name)
                elif weight: name='Weight DMA; batch/target unavailable; '+name
                else: name='Other H2D (expert outputs / metadata / inputs); '+name
            elif cat=='D2D':
                lane='D2D weights' if info else 'D2D other'
                name=(f'Weight commit {info["commit_id"]}: target S{info["target_segment"]} L{info["layer"]} E{info["expert"]}' if info else 'Other D2D')+f'; {args.get("bytes",0)} bytes'
            else:
                lane={'GPU':'GPU kernels','CPU':'CPU experts'}.get(cat,cat)
                name=r['name']
            add(a,b,lane,name,bytes=args.get('bytes',0),
                target=int(info['target_segment']) if info else None,
                batch=int(info['batch_id']) if info and info['batch_id'] else None)
            if cat=='GPU' and r['name'].startswith('_copy_mapped_output_kernel'):
                add(a,b,'GPU mapped read','Subset of GPU kernels: CPU output read via mapped host memory; kernel wall time, not DMA duration')
    runtime={r['correlationId']:dict(r) for r in db.execute('SELECT * FROM CUPTI_ACTIVITY_KIND_RUNTIME')}
    for c in db.execute('SELECT * FROM CUPTI_ACTIVITY_KIND_MEMCPY WHERE copyKind=1 AND bytes IN (3145728,6291456,9437184)'):
        api=runtime[c['correlationId']]
        info=dma.get(c['correlationId'])
        add((api['start']-origin)/1e6,(api['end']-origin)/1e6,'Host weight-copy API',
            f'cudaMemcpyAsync host call; correlation {c["correlationId"]}; '+
            (f'batch {info["batch_id"]} -> target S{info["target_segment"]}' if info else 'batch ID unavailable'),
            target=int(info['target_segment']) if info else None)
    if diagnostic:
        for row in json.loads((folder/'attributed_records.json').read_text()):
            if row['kind'] in ('host_publish_direct_active_ready','host_drain_direct_active_ready'):
                add(row['start_ms'],row['end_ms'],'Host publication',row['kind']+' (host wall span, includes original waits)')
            if row['kind'] not in ('metadata_offload','metadata_process'):continue
            lane='Host metadata hook/offload' if row['kind']=='metadata_offload' else 'Host metadata process'
            add(row['start_ms'],row['end_ms'],lane,
                f'{row["kind"]} id={row["id"]} step={row.get("step")}; includes original waits and host bookkeeping')
    else:
        for row in db.execute("SELECT start,end,text FROM NVTX_EVENTS WHERE text LIKE 'nano:draft_segment_metadata:%'"):
            add((row['start']-origin)/1e6,(row['end']-origin)/1e6,'Host metadata hook/offload',row['text'])
    db.close()
    # Keep host/device events in the full decode range; device data already has this extent.
    events=[e for e in events if e['b']>rounds[0]['a'] and e['a']<rounds[-1]['b']]
    intervals={lane:[(e['a'],e['b']) for e in events if e['lane']==lane] for lane in LANES}
    segment_rows=[]
    gap_rows=[]
    for original in summary['segment_rows']:
        r=dict(original)
        for lane in ('H2D weights','H2D other','D2D weights','D2D other','GPU mapped read'):
            key=lane.lower().replace(' ','_')
            active=clip(intervals[lane],r['start_ms'],r['end_ms'])
            r[key+'_busy_ms']=duration(active)
            r[key+'_copy_overlap_count']=sum(e['lane']==lane and e['a']<r['end_ms'] and e['b']>r['start_ms'] for e in events)
            for a,b in complement(active,r['start_ms'],r['end_ms']):
                gap_rows.append(dict(uid=r['uid'],lane=lane,start_ms=a,end_ms=b,duration_ms=b-a,
                                     meaning='No DMA on this lane; waiting cause is not inferred'))
        segment_rows.append(r)
    # Record full call-window totals, including copies before S0 / after S3.
    phase_rows=[]
    for p in phases:
        ss=[s for s in segments if s['round']==p['round'] and s['phase']==p['phase'] and s['draft']==p['draft']]
        first,last=min(s['a'] for s in ss),max(s['b'] for s in ss)
        phase_rows.append(dict(name=p['name'],round=p['round'],draft=p['draft'],phase=p['phase'],
            start_ms=p['a'],end_ms=p['b'],full_call_ms=p['b']-p['a'],
            gpu_segment_envelope_start_ms=first,gpu_segment_envelope_end_ms=last,
            weight_h2d_full_call_ms=duration(clip(intervals['H2D weights'],p['a'],p['b'])),
            weight_h2d_before_s0_ms=duration(clip(intervals['H2D weights'],p['a'],first)),
            weight_h2d_after_s3_ms=duration(clip(intervals['H2D weights'],last,p['b']))))
    return dict(label=label,events=events,segments=segments,phases=phases,rounds=rounds,
                intervals=intervals,segment_rows=segment_rows,phase_rows=phase_rows,gap_rows=gap_rows,batches=batches)


def window(d,round_id,phase='all'):
    if phase=='all': return next(r for r in d['rounds'] if r['round']==round_id)
    return next(p for p in d['phases'] if p['round']==round_id and
                (phase=='verify' and p['phase']=='verify' or phase.startswith('draft') and p['phase']=='draft' and p['draft']==int(phase[5:])))


def plot(output, selections, stem, title, detail):
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(len(selections),1,figsize=(17,7.2*len(selections)),squeeze=False)
    selected_lanes=[x for x in LANES if x!='Host metadata process' or any(d['batches'] for d,_,_ in selections)]
    width=max(window(d,r,p)['b']-window(d,r,p)['a'] for d,r,p in selections)
    for ax,(d,r,p) in zip(axes.flat,selections):
        w=window(d,r,p);a,b=w['a'],w['b']
        n=len(selected_lanes)
        for i,lane in enumerate(selected_lanes):
            y=n-i-1
            ax.broken_barh([(0,b-a)],(y-.3,.6),facecolors='#f0f1f3',linewidth=0)
            events=[e for e in d['events'] if e['lane']==lane and e['a']<b and e['b']>a]
            if lane in ('H2D weights','Host weight-copy API','D2D weights') and d['batches']:
                groups=defaultdict(list)
                for e in events: groups[e.get('target')].append((max(a,e['a']),min(b,e['b'])))
                for target, spans in groups.items():
                    ax.broken_barh([(x-a,z-x) for x,z in spans],(y-.3,.6),
                                  facecolors=SEG_COLORS[target] if target is not None else COLORS[LANES.index(lane)],linewidth=0)
            else:
                spans=clip(d['intervals'][lane],a,b)
                ax.broken_barh([(x-a,z-x) for x,z in spans],(y-.3,.6),facecolors=COLORS[LANES.index(lane)],linewidth=0)
            if lane in ('H2D other','D2H'):
                # Ticks are event-start markers on their own baseline, not widened duration bars.
                starts=[e['a']-a for e in events if a<=e['a']<b]
                ax.plot(starts,[y-.38]*len(starts),'|',markersize=2.5,color=COLORS[LANES.index(lane)],markeredgewidth=.45,linestyle='none')
            active=duration(clip(d['intervals'][lane],a,b))
            ax.text(1.006,y,f'{active:.4f} ms',transform=ax.get_yaxis_transform(),va='center',fontsize=8.5)
        for s in d['segments']:
            if s['a']>=b or s['b']<=a:continue
            x,z=max(a,s['a']),min(b,s['b'])
            ax.broken_barh([(x-a,z-x)],(n-.18,.40),facecolors=SEG_COLORS[s['segment']],alpha=.55,linewidth=0)
            label=('V' if s['phase']=='verify' else f'D{s["draft"]}')+f' S{s["segment"]}'
            ax.text((x+z)/2-a,n+.35,label,ha='center',fontsize=7,rotation=35 if p=='all' else 0)
        ax.text(-.012,n,'GPU segment span',transform=ax.get_yaxis_transform(),ha='right',va='center',fontsize=8)
        ax.set_yticks(range(n-1,-1,-1),selected_lanes)
        ax.set_ylim(-.65,n+1.15);ax.set_xlim(0,width*1.003)
        ax.grid(axis='x',alpha=.12)
        ax.set_title(f'{d["label"]} | R{r} {p} | full call window {b-a:.3f} ms',loc='left',fontweight='bold',fontsize=12)
        ax.set_xlabel('Time from full call / round start (ms)')
    fig.suptitle(title,fontsize=14,fontweight='bold')
    fig.text(.015,.024,detail,fontsize=9)
    fig.text(.015,.008,'Widths = actual intervals; tiny ticks below H2D-other / D2H mark starts only. Gray = no activity. Mapped read is a GPU-kernel subset, not DMA. Host work is separate from CPU experts.',fontsize=9)
    fig.tight_layout(rect=(0,.055,.94,.96),h_pad=2)
    for ext in ('png','pdf','svg'):fig.savefig(output/f'{stem}.{ext}',dpi=185)
    plt.close(fig)



def main():
    import matplotlib
    matplotlib.use('Agg')
    matplotlib.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none'})
    folder=HERE/'profile';output=HERE/'plots';output.mkdir(exist_ok=True)
    data={mode:load(folder,mode,'Incremental '+mode.upper()+' (profile)',mode=='on') for mode in ('off','on')}
    for key,d in data.items():
        csv_write(output/f'{key}_segments.csv',d['segment_rows'])
        csv_write(output/f'{key}_full_phases.csv',d['phase_rows'])
        csv_write(output/f'{key}_transfer_gaps.csv',d['gap_rows'])
    for phase,stem in [('all','round2_off_on'),('draft1','round2_draft1_off_on'),('verify','round2_verify_off_on')]:
        plot(output,[(data[m],2,phase) for m in ('off','on')],stem,
             'Qwen adaptive-budget cache update | fixed K=4 | explicit profile OFF / ON',
             'All times are from CUPTI / native NVTX. Weight DMA colors = recorded target S0 blue, S1 cyan, S2 green, S3 purple. Mapped read is part of GPU kernels.')
    selected=json.loads((folder/'selected_pairs.json').read_text())
    pair=selected.get('both_accept_4',selected['largest_same_accepted'])
    plot(output,[(data[m],pair[m+'_round'],'verify') for m in ('off','on')],'verify_equal_acceptance',
         f'Post-hoc verify example | both accept {pair["off_accepted"]} draft tokens | K=4',
         'Selected after viewing all full K=4 pairs; contexts/cache states differ. This figure is illustrative, not an end-to-end performance estimate.')
    plot(output,[(data['on'],2,'draft1')],'on_draft_boundary_targets',
         'Incremental ON R2 D1 | prefetch at segment entry | packed H2D and safe D2D',
         'Batch target is recorded at submission; actual DMA position is independent of the GPU segment executing at that time.')
    from viewer import write_viewer
    write_viewer(output,data,LANES,COLORS,SEG_COLORS)
    validation={}
    for key,d in data.items():
        assert all(duration(clip(d['intervals']['CPU experts'],p['a'],p['b']))==0 for p in d['phases'] if p['phase']=='draft')
        validation[key]=dict(events=len(d['events']),segments=len(d['segments']),phase_windows=len(d['phases']),
            draft_cpu_expert_time_zero=True,mapped_read_kernels=sum(e['lane']=='GPU mapped read' for e in d['events']))
    (output/'validation.json').write_text(json.dumps(validation,indent=2)+'\n')
    print(json.dumps(validation,indent=2))


if __name__=='__main__':main()
