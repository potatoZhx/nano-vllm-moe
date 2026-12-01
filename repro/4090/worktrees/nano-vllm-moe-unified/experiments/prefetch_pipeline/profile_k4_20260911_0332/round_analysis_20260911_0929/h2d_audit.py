"""Audit actual H2D DMA versus asynchronous segment graph submission."""
import csv
import json
from pathlib import Path
import sqlite3
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from analyze import clip,duration


def save_csv(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def main():
    source=HERE.parent/'results_with_wait';output=HERE/'results'
    output.mkdir(exist_ok=True)
    db=sqlite3.connect(f'file:{(source/"on.sqlite").resolve()}?mode=ro',uri=True)
    db.row_factory=sqlite3.Row
    names=dict(db.execute('SELECT id,value FROM StringIds'))
    runtime={r['correlationId']:dict(r) for r in db.execute('SELECT * FROM CUPTI_ACTIVITY_KIND_RUNTIME')}
    copies=[dict(r) for r in db.execute('SELECT * FROM CUPTI_ACTIVITY_KIND_MEMCPY WHERE copyKind=1 ORDER BY start')]
    weights=[r for r in copies if r['bytes'] in (6291456,3145728) and r['streamId']==16]
    assert len(weights)==2030
    assert len({r['correlationId'] for r in weights})==len(weights)
    assert all(r['correlationId'] in runtime and names[runtime[r['correlationId']]['nameId']]=='cudaMemcpyAsync_v3020' for r in weights)
    summary=json.loads((source/'summary.json').read_text())['on']
    origin=db.execute("SELECT start FROM NVTX_EVENTS WHERE text='round:R0'").fetchone()[0]
    phase=dict(db.execute("SELECT start,end,globalTid FROM NVTX_EVENTS WHERE text='phase:verify:R2:B5'").fetchone())
    a,b,main_tid=phase['start'],phase['end'],phase['globalTid']
    graphs=[dict(r) for r in db.execute("SELECT start,end,text FROM NVTX_EVENTS WHERE text LIKE 'graph:verify:%' AND start>=? AND end<=? ORDER BY start",(a,b))]
    hooks=[dict(r) for r in db.execute("SELECT start,end,text FROM NVTX_EVENTS WHERE text LIKE 'nano:verify_segment_prefetch_start:%' AND start>=? AND end<=? ORDER BY start",(a,b))]
    assert len(graphs)==len(hooks)==4
    segs=[r for r in summary['segment_rows'] if r['round']==2 and r['phase']=='verify']
    batches=[]
    batch_events=[]
    for i,graph in enumerate(graphs):
        end=hooks[i+1]['start'] if i<3 else b
        batch=[r for r in weights if runtime[r['correlationId']]['globalTid']==main_tid
               and graph['end']<=runtime[r['correlationId']]['start']<end]
        assert len(batch)==8 and sum(r['bytes'] for r in batch)==4*9*1024*1024
        batch_events.append(batch)
        batches.append(dict(after_host_segment=i,target_segment_from_code=(i+1)%4,
            copies=8,experts=4,mib=36,
            host_submit_start_ms=(min(runtime[r['correlationId']]['start'] for r in batch)-a)/1e6,
            host_submit_end_ms=(max(runtime[r['correlationId']]['end'] for r in batch)-a)/1e6,
            dma_start_ms=(min(r['start'] for r in batch)-a)/1e6,
            dma_end_ms=(max(r['end'] for r in batch)-a)/1e6,
            dma_busy_ms=duration([(r['start'],r['end']) for r in batch])/1e6,
            actual_gpu_segment_during_dma=0,
            attribution='Main-thread copies after graph replay and before next segment hook; target inferred from synchronous boundary code.'))
        assert all(segs[0]['start_ms']*1e6+origin<=r['start']<r['end']<=segs[0]['end_ms']*1e6+origin for r in batch)
    segments=[]
    for s in segs:
        start=s['start_ms']*1e6+origin;end=s['end_ms']*1e6+origin
        segments.append(dict(segment=s['segment'],gpu_start_ms=(start-a)/1e6,gpu_end_ms=(end-a)/1e6,
            host_graph_start_ms=(graphs[s['segment']]['start']-a)/1e6,
            host_graph_end_ms=(graphs[s['segment']]['end']-a)/1e6,
            h2d_all_busy_ms=s['h2d_busy_ms'],
            h2d_weight_busy_ms=duration(clip([(r['start'],r['end']) for r in weights],start,end))/1e6))
    save_csv(output/'round2_verify_prefetch_batches.csv',batches)
    save_csv(output/'weight_h2d_events.csv',[
        dict(correlation_id=r['correlationId'],stream=r['streamId'],bytes=r['bytes'],
             dma_start_ms=(r['start']-origin)/1e6,dma_end_ms=(r['end']-origin)/1e6,
             dma_duration_ms=(r['end']-r['start'])/1e6,
             host_api_start_ms=(runtime[r['correlationId']]['start']-origin)/1e6,
             host_api_end_ms=(runtime[r['correlationId']]['end']-origin)/1e6,
             submit_thread='main' if runtime[r['correlationId']]['globalTid']==main_tid else 'worker')
        for r in weights])
    save_csv(output/'round2_verify_h2d_by_execution_segment.csv',segments)
    draft_rows=[]
    for s in summary['segment_rows']:
        if s['round']!=2 or s['phase']!='draft':continue
        draft_rows.append({k:s[k] for k in ('draft','segment','start_ms','end_ms','h2d_busy_ms')})
    save_csv(output/'round2_draft_h2d_by_execution_segment.csv',draft_rows)
    audit=dict(copy_count=len(weights),six_mib_copies=sum(r['bytes']==6291456 for r in weights),
        three_mib_copies=sum(r['bytes']==3145728 for r in weights),
        every_recorded_weight_dma_has_unique_runtime_correlation=True,
        note='This checks recorded events, not an absolute proof against all possible CUPTI loss. The original Nsight diagnostics remain applicable.',
        verify_round=2,segments=segments,batches=batches,
        draft_round2_metadata_boundary_events=16,
        draft_no_dma_reason_limit='Old trace has metadata enqueue NVTX ranges but no candidate/skip/batch-ID snapshots; individual zero-copy reasons cannot be recovered exactly.')
    assert db.execute("SELECT count(*) FROM NVTX_EVENTS WHERE text LIKE 'nano:draft_segment_metadata:%' AND start>=(SELECT start FROM NVTX_EVENTS WHERE text='round:R2') AND end<=(SELECT end FROM NVTX_EVENTS WHERE text='round:R2')").fetchone()[0]==16
    (output/'h2d_audit.json').write_text(json.dumps(audit,indent=2)+'\n')

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    matplotlib.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none'})
    colors=['#3978b8','#16a6b3','#55a463','#9565b5']
    fig,axes=plt.subplots(2,1,figsize=(15,8))
    for ax,limit,title in zip(axes,[(b-a)/1e6,33],['Full verify window','First 33 ms: all four prefetch batches complete during GPU S0']):
        for row in range(5):ax.broken_barh([(0,min(limit,(b-a)/1e6))],(row-.3,.6),facecolors='#f0f1f3',linewidth=0)
        for i,g in enumerate(graphs):
            x=(g['start']-a)/1e6;end=(g['end']-a)/1e6
            ax.broken_barh([(x,end-x)],(4-.3,.6),facecolors=colors[i],linewidth=0)
            ax.text((x+end)/2,4.42,f'S{i}',ha='center',fontsize=9)
        for s in segments:
            x=s['gpu_start_ms'];end=s['gpu_end_ms']
            if x>=limit:continue
            ax.broken_barh([(x,end-x)],(3-.3,.6),facecolors=colors[s['segment']],alpha=.65,linewidth=0)
            ax.text((x+min(end,limit))/2,3.4,f'GPU S{s["segment"]}',ha='center',fontsize=9)
        for batch,events in zip(batches,batch_events):
            x=batch['host_submit_start_ms'];end=batch['host_submit_end_ms']
            color=colors[batch['target_segment_from_code']]
            ax.broken_barh([(x,end-x)],(2-.3,.6),facecolors=color,linewidth=0)
            x=batch['dma_start_ms'];end=batch['dma_end_ms']
            ax.broken_barh([((r['start']-a)/1e6,(r['end']-r['start'])/1e6) for r in events],
                          (1-.3,.6),facecolors=color,linewidth=0)
            if limit==33:
                ax.text((x+end)/2,1.42,f'target S{batch["target_segment_from_code"]}\n4 experts',ha='center',fontsize=8)
        worker=[r for r in weights if runtime[r['correlationId']]['globalTid']!=main_tid]
        ax.broken_barh([((x-a)/1e6,(y-x)/1e6) for x,y in clip([(r['start'],r['end']) for r in worker],a,a+limit*1e6)],(-.3,.6),facecolors='#ef9737',linewidth=0)
        ax.set_yticks(range(4,-1,-1),['Host graph.replay()','GPU segment span','Host prefetch submit','Main-thread weight DMA','Worker weight DMA'])
        ax.set_xlim(0,limit);ax.set_ylim(-.6,5);ax.grid(axis='x',alpha=.15)
        ax.set_title(title,loc='left',fontweight='bold');ax.set_xlabel('Time from verify call start (ms)')
    fig.suptitle('Prefetch ON · round 2 · host segment boundaries are ahead of GPU execution',fontsize=14,fontweight='bold')
    fig.text(.01,.015,'Host prefetch submit = first-to-last API envelope (not CPU expert computation). '
             'Main-thread DMA colors denote target segments inferred from code. Worker batches have no recorded target IDs.',fontsize=9)
    fig.tight_layout(rect=(0,.06,1,.94),h_pad=2)
    for ext in ('png','pdf','svg'):fig.savefig(output/f'h2d_submission_vs_execution.{ext}',dpi=190)
    plt.close(fig);db.close()
    print(json.dumps(audit,indent=2))


if __name__=='__main__':main()
