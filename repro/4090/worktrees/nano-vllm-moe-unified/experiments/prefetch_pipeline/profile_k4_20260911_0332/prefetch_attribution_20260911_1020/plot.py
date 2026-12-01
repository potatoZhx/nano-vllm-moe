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
         'D2H', 'CPU experts', 'CPU queue', 'CPU result sync']
COLORS = ['#596882', '#b18444', '#879ab4', '#8a91a0', '#2769b0', '#e88a2e',
          '#bc6632', '#9461b7', '#26905b', '#c75a5a', '#b0904a']
SEG_COLORS = ['#3978b8', '#16a6b3', '#55a463', '#9565b5']


def load(folder, mode, label, diagnostic=False):
    summary = json.loads((folder/'summary.json').read_text())[mode]
    raw = json.load(gzip.open(folder/f'{mode}.timeline.json.gz','rt'))['traceEvents']
    db = sqlite3.connect(f'file:{folder/f"{mode}.sqlite"}?mode=ro', uri=True)
    db.row_factory = sqlite3.Row
    origin = db.execute("SELECT start FROM NVTX_EVENTS WHERE text='round:R0'").fetchone()[0]
    events, segments, phases, rounds = [], [], [], []
    dma = {}
    batches = []
    if diagnostic:
        with (folder/'prefetch_dma.csv').open() as f:
            dma = {int(r['correlation']):r for r in csv.DictReader(f)}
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
        elif cat in ('GPU','H2D','D2H','CPU','CPU queue','CPU result sync'):
            args=r['args']; info=dma.get(args.get('correlation')) if cat=='H2D' else None
            if cat=='H2D':
                weight=args.get('bytes') in (3145728,6291456)
                lane='H2D weights' if weight else 'H2D other'
                name=f'{args.get("bytes",0)} bytes; stream {args.get("stream")}; graph {args.get("uid") or "none"}'
                if info:
                    name=(f'batch {info["batch_id"]} {info["source"]} from R{info["source_round"]} D{info["source_draft"]}'
                          f' -> target S{info["target_segment"]}, L{info["layer"]} E{info["expert"]}; '+name)
                elif weight: name='Weight DMA; no recorded batch/target ID in original trace; '+name
                else: name='Other H2D (expert outputs / metadata / inputs); '+name
            else:
                lane={'GPU':'GPU kernels','CPU':'CPU experts'}.get(cat,cat)
                name=r['name']
            add(a,b,lane,name,bytes=args.get('bytes',0),
                target=int(info['target_segment']) if info else None,
                batch=int(info['batch_id']) if info else None)
    runtime={r['correlationId']:dict(r) for r in db.execute('SELECT * FROM CUPTI_ACTIVITY_KIND_RUNTIME')}
    for c in db.execute('SELECT * FROM CUPTI_ACTIVITY_KIND_MEMCPY WHERE copyKind=1 AND bytes IN (3145728,6291456)'):
        api=runtime[c['correlationId']]
        info=dma.get(c['correlationId'])
        add((api['start']-origin)/1e6,(api['end']-origin)/1e6,'Host weight-copy API',
            f'cudaMemcpyAsync host call; correlation {c["correlationId"]}; '+
            (f'batch {info["batch_id"]} -> target S{info["target_segment"]}' if info else 'batch ID unavailable'),
            target=int(info['target_segment']) if info else None)
    if diagnostic:
        for row in json.loads((folder/'attributed_records.json').read_text()):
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
        for lane in ('H2D weights','H2D other'):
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
    fig,axes=plt.subplots(len(selections),1,figsize=(17,5.8*len(selections)),squeeze=False)
    selected_lanes=[x for x in LANES if x!='Host metadata process' or any(d['batches'] for d,_,_ in selections)]
    width=max(window(d,r,p)['b']-window(d,r,p)['a'] for d,r,p in selections)
    for ax,(d,r,p) in zip(axes.flat,selections):
        w=window(d,r,p);a,b=w['a'],w['b']
        n=len(selected_lanes)
        for i,lane in enumerate(selected_lanes):
            y=n-i-1
            ax.broken_barh([(0,b-a)],(y-.3,.6),facecolors='#f0f1f3',linewidth=0)
            events=[e for e in d['events'] if e['lane']==lane and e['a']<b and e['b']>a]
            if lane in ('H2D weights','Host weight-copy API') and d['batches']:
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
    fig.text(.015,.008,'Widths = actual intervals; tiny ticks below H2D-other / D2H mark starts only. Gray = no activity on that lane. Host work is separate from CPU expert computation.',fontsize=9)
    fig.tight_layout(rect=(0,.055,.94,.96),h_pad=2)
    for ext in ('png','pdf','svg'):fig.savefig(output/f'{stem}.{ext}',dpi=185)
    plt.close(fig)


def plot_followthrough(output, d, diagnostic_folder):
    import matplotlib.pyplot as plt
    rows=list(csv.DictReader((diagnostic_folder/'draft_metadata_chain.csv').open()))
    rows=[r for r in rows if r['round']=='2' and r['draft']=='1']
    batches=[b for b in d['batches'] if b['round']==2 and b['draft']==1 and b['source']!='verify_boundary']
    ids={b['id'] for b in batches}
    dma=[e for e in d['events'] if e['lane']=='H2D weights' and e.get('batch') in ids]
    a=window(d,2,'draft1')['a'];b=max(e['b'] for e in dma)+1
    fig,ax=plt.subplots(figsize=(17,7.5))
    labels=['D1 metadata offload API','D1 metadata D2H end (point)', 'Metadata worker (all items)',
            'D1 prefetch batch host span','D1-origin weight H2D','GPU kernels']
    for y in range(6):ax.broken_barh([(0,b-a)],(y-.3,.6),facecolors='#f0f1f3',linewidth=0)
    own_metadata={int(r['metadata_id']) for r in rows}
    for record in json.loads((diagnostic_folder/'attributed_records.json').read_text()):
        if record['kind']!='metadata_process' or record['metadata_id'] in own_metadata:continue
        x,z=max(a,record['start_ms']),min(b,record['end_ms'])
        if z<=x:continue
        ax.broken_barh([(x-a,z-x)],(2.7,.6),facecolors='#d0d5db',edgecolors='#8f99a7',hatch='///',linewidth=.3)
        if z-x>4:
            ax.text((x+z)/2-a,3,'previous verify metadata' if record['mode']!='draft' else 'other draft metadata',ha='center',va='center',fontsize=8)
    for r in rows:
        s=int(r['segment']);color=SEG_COLORS[s]
        x,z=float(r['enqueue_start_ms']),float(r['enqueue_end_ms'])
        ax.broken_barh([(x-a,z-x)],(4.7,.6),facecolors=color,linewidth=0)
        ax.text((x+z)/2-a,5.4,f'D1 S{s}',ha='center',fontsize=8)
        end=float(r['metadata_d2h_end_ms'])
        ax.plot(end-a,4,marker='|',markersize=14,color=color)
        x,z=float(r['worker_start_ms']),float(r['worker_end_ms'])
        ax.broken_barh([(x-a,z-x)],(2.7,.6),facecolors=color,alpha=.7,linewidth=0)
        ax.annotate('',xy=(x-a,3.35),xytext=(end-a,3.85),
                    arrowprops=dict(arrowstyle='->',color=color,lw=.8,linestyle='--'))
    for batch in batches:
        x,z=batch['start_ms'],batch['end_ms'];color=SEG_COLORS[batch['target_segment']]
        ax.broken_barh([(x-a,z-x)],(1.7,.6),facecolors=color,linewidth=0)
        ax.text(x-a if batch['source']=='phase1' else (x+z)/2-a,2.42,
                f'B{batch["id"]} -> S{batch["target_segment"]}\n{batch["submitted"]} experts',
                ha='left' if batch['source']=='phase1' else 'center',fontsize=8)
    for e in dma:
        ax.broken_barh([(e['a']-a,e['b']-e['a'])],(.7,.6),facecolors=SEG_COLORS[e['target']],linewidth=0)
    spans=clip(d['intervals']['GPU kernels'],a,b)
    ax.broken_barh([(x-a,z-x) for x,z in spans],(-.3,.6),facecolors=COLORS[4],linewidth=0)
    for p in d['phases']:
        if p['a']>=b or p['b']<=a:continue
        x,z=max(a,p['a']),min(b,p['b'])
        ax.broken_barh([(x-a,z-x)],(6,.45),facecolors='#dce8f3',edgecolors='white',linewidth=1)
        ax.text((x+z)/2-a,6.18,f'R{p["round"]} D{p["draft"]}',ha='center',va='center')
        ax.axvline(x-a,color='#98a4b3',lw=.7,ls='--')
    ax.set_yticks(range(5,-1,-1),labels);ax.set_ylim(-.6,6.9);ax.set_xlim(0,b-a)
    ax.set_title('Diagnostic ON R2 | follow D1-origin metadata and prefetch through D2 / D3',loc='left',fontweight='bold',fontsize=14)
    ax.set_xlabel('Time from D1 call start (ms)');ax.grid(axis='x',alpha=.15)
    s0=next(x for x in batches if x['frontier']==11)
    fig.text(.02,.055,f'Metadata colors = source segment. Prefetch / DMA colors = recorded target segment. D1 S0 -> S3: batch {s0["id"]}, {s0["submitted"]} experts.',fontsize=10)
    fig.text(.02,.028,'Dashed arrows: D2H end to worker start. Hatched worker spans: other metadata items. Weight lane shows D1-origin DMA only; GPU lane shows all kernels.',fontsize=9)
    fig.tight_layout(rect=(0,.09,1,.98))
    for ext in ('png','pdf','svg'):fig.savefig(output/f'draft1_batch_followthrough.{ext}',dpi=185)
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--diagnostic-dir',type=Path,default=HERE/'diagnostic')
    parser.add_argument('--output',type=Path,default=HERE/'plots')
    args=parser.parse_args()
    import matplotlib
    matplotlib.use('Agg')
    matplotlib.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none'})
    original=HERE.parent/'results_with_wait'
    output=args.output.resolve();output.mkdir(parents=True,exist_ok=True)
    data={mode:load(original,mode,'Original '+mode.upper()) for mode in ('off','on')}
    data['diagnostic']=load(args.diagnostic_dir.resolve(),'on','Diagnostic ON (additional probes)',True)
    for key,d in data.items():
        csv_write(output/f'{key}_segments.csv',d['segment_rows'])
        csv_write(output/f'{key}_full_phases.csv',d['phase_rows'])
        csv_write(output/f'{key}_h2d_gaps.csv',d['gap_rows'])
    plot(output,[(data[m],2,'all') for m in ('off','on')],'original_round2_corrected',
         'Qwen3-30B-A3B | fixed K=4 | original OFF / ON measurements',
         'Full round; H2D weights and other H2D separated. Original worker transfers have no recorded target / batch IDs.')
    plot(output,[(data[m],2,'draft1') for m in ('off','on')],'original_draft1_full_window',
         'Round 2, Draft 1 | include pre-graph and post-graph transfers',
         'The original phase-1 weight H2D before GPU S0 remains visible; CPU expert compute is zero in draft.')
    plot(output,[(data['off'],13,'verify'),(data['on'],15,'verify')],'original_verify_4accepted_corrected',
         'Both rounds accept 4 / 4 drafts | original OFF R13 versus ON R15',
         'Post-hoc illustrative pair: different contexts and cache states. Original verification times remain unchanged.')
    plot(output,[(data['diagnostic'],2,'draft1'),(data['diagnostic'],2,'draft2')],'diagnostic_draft_chain',
         'Recorded prefetch batches | source boundary and actual DMA can be in different calls',
         'Weight DMA / host copy colors = recorded target S0 blue, S1 cyan, S2 green, S3 purple. Metadata processing includes original waits.')
    plot(output,[(data['diagnostic'],2,'verify')],'diagnostic_verify_targets',
         'Diagnostic ON R2 verify | actual weight DMA colored by recorded target segment',
         'Source round/draft, target segment, layer/expert, batch ID and runtime correlation are available in the interactive viewer and CSV.')
    plot_followthrough(output,data['diagnostic'],args.diagnostic_dir.resolve())
    from viewer import write_viewer
    write_viewer(output,data,LANES,COLORS,SEG_COLORS)
    validation={}
    for key,d in data.items():
        assert all(r['weight_h2d_full_call_ms']+1e-8>=r['weight_h2d_before_s0_ms']+r['weight_h2d_after_s3_ms'] for r in d['phase_rows'])
        assert all(duration(clip(d['intervals']['CPU experts'],p['a'],p['b']))==0 for p in d['phases'] if p['phase']=='draft')
        validation[key]=dict(events=len(d['events']),segments=len(d['segments']),
            phase_windows=len(d['phases']),draft_cpu_expert_time_zero=True)
    old_d1=next(p for p in data['on']['phase_rows'] if p['round']==2 and p['phase']=='draft' and p['draft']==1)
    assert old_d1['weight_h2d_before_s0_ms']>0
    validation['original_on_R2_D1']=old_d1
    (output/'validation.json').write_text(json.dumps(validation,indent=2)+'\n')
    print(json.dumps(validation,indent=2))


if __name__=='__main__':main()
