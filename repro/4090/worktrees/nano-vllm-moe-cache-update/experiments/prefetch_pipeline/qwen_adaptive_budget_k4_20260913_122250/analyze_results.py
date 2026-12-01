"""Native CPU/device extraction, packed transfer/commit attribution and acceptance checks."""
from collections import Counter,defaultdict
import json
from pathlib import Path
import sqlite3
import statistics
from analyze import extract,csv_write,duration
from acceptance import reconstruct,candidates

HERE=Path(__file__).resolve().parent


def attribute(folder):
    result=json.loads((folder/'on.json').read_text());records=result['prefetch_audit']
    by_id={r['id']:r for r in records}
    db=sqlite3.connect(f'file:{folder/"on.sqlite"}?mode=ro',uri=True);db.row_factory=sqlite3.Row
    origin=db.execute("SELECT start FROM NVTX_EVENTS WHERE text='round:R0'").fetchone()[0]
    for n in db.execute("SELECT start,end,text,globalTid FROM NVTX_EVENTS WHERE text LIKE 'audit:%'"):
        row=by_id[int(n['text'].split(':')[-1])]
        row.update(start=n['start'],end=n['end'],thread=n['globalTid'],
                   start_ms=(n['start']-origin)/1e6,end_ms=(n['end']-origin)/1e6)
    assert all('start' in r and 'end' in r for r in records)
    runtime={r['correlationId']:dict(r) for r in db.execute('SELECT * FROM CUPTI_ACTIVITY_KIND_RUNTIME')}
    copies=[dict(r) for r in db.execute('SELECT * FROM CUPTI_ACTIVITY_KIND_MEMCPY ORDER BY start')]
    def matched(row,kind):
        return [c for c in copies if c['copyKind']==kind and c['correlationId'] in runtime
            and runtime[c['correlationId']]['globalTid']==row['thread']
            and row['start']<=runtime[c['correlationId']]['start']<=runtime[c['correlationId']]['end']<=row['end']]
    transfers=[r for r in records if r['kind']=='transfer'];batches=[r for r in records if r['kind']=='batch']
    phases=[dict(r) for r in db.execute("SELECT start,end,text FROM NVTX_EVENTS WHERE text LIKE 'phase:%' ORDER BY start")]
    dma=[];tickets={}
    for t in transfers:
        cs=matched(t,1)
        assert [c['bytes'] for c in cs]==[9*1024**2],(t,cs)
        batch=by_id[t['batch_id']]
        tickets[(t['layer'],t['expert'],t['slot'],t['generation'])]=t
        for c in cs:
            api=runtime[c['correlationId']]
            dma.append(dict(transfer_id=t['id'],batch_id=batch['id'],source=batch['source'],
                source_round=batch['round'],source_draft=batch['draft'],source_frontier=batch['frontier'],
                target_segment=batch['target_segment'],layer=t['layer'],expert=t['expert'],
                slot=t['slot'],generation=t['generation'],bytes=c['bytes'],stream=c['streamId'],
                correlation=c['correlationId'],host_api_start_ms=(api['start']-origin)/1e6,
                host_api_end_ms=(api['end']-origin)/1e6,dma_start_ms=(c['start']-origin)/1e6,
                dma_end_ms=(c['end']-origin)/1e6,dma_duration_ms=(c['end']-c['start'])/1e6,
                actual_phase_at_dma_start=next((p['text'] for p in phases if p['start']<=c['start']<p['end']),'between_calls')))
    all_weights=[c for c in copies if c['copyKind']==1 and c['bytes'] in (3*1024**2,6*1024**2,9*1024**2)]
    assert len(dma)==len(all_weights)==len(transfers)
    assert {c['correlationId'] for c in all_weights}=={r['correlation'] for r in dma}
    csv_write(folder/'prefetch_dma.csv',dma)
    commits=[]
    for r in records:
        if r['kind']!='weight_commit':continue
        cs=matched(r,8)
        assert sorted(c['bytes'] for c in cs)==([3*1024**2,6*1024**2] if r['committed'] else []),(r,cs)
        t=tickets.get((r['layer'],r['expert'],r['slot'],r['generation']))
        for c in cs:
            commits.append(dict(commit_id=r['id'],transfer_id=t['id'] if t else None,batch_id=t['batch_id'] if t else None,
                target_segment=r['layer']//12,layer=r['layer'],expert=r['expert'],bytes=c['bytes'],
                correlation=c['correlationId'],dma_start_ms=(c['start']-origin)/1e6,dma_end_ms=(c['end']-origin)/1e6,
                dma_duration_ms=(c['end']-c['start'])/1e6,stream=c['streamId']))
    assert len({r['correlation'] for r in commits})==len(commits)
    csv_write(folder/'weight_d2d.csv',commits)
    rows=[]
    for b in batches:
        cs=[c for c in dma if c['batch_id']==b['id']]
        assert len(cs)==b['submitted']
        budget=b.get('source_budget',{})
        rows.append(dict(batch_id=b['id'],source=b['source'],round=b['round'],draft=b['draft'],
            step=b['step'],frontier=b['frontier'],source_segment=(b['target_segment']-1)%4,
            target_segment=b['target_segment'],submitted=b['submitted'],outcome=b['outcome'],
            candidates_yielded=len(b['candidates_yielded']),source_layers=b.get('source_layers',{}),
            adaptive_budget=b['adaptive_budget'],inflight_before=b['inflight_before'],
            predicted_source_ms=b.get('predicted_source_ms'),
            adaptive_capacity=budget.get('last_capacity'),
            adaptive_multiplier=budget.get('multiplier'),
            adaptive_transfer_ms=budget.get('transfer_ms'),
            adaptive_launch_ms=budget.get('launch_ms'),
            host_start_ms=b['start_ms'],host_end_ms=b['end_ms'],
            dma_first_ms=min((c['dma_start_ms'] for c in cs),default=None),
            dma_last_ms=max((c['dma_end_ms'] for c in cs),default=None),
            dma_busy_ms=duration([(c['dma_start_ms'],c['dma_end_ms']) for c in cs])))
    csv_write(folder/'prefetch_batches.csv',rows)
    grouped=defaultdict(list)
    for b in batches:grouped[(b['round'],b['draft'],b['source'])].append(b['target_segment'])
    assert all(v==[1,2,3,0] for v in grouped.values()),grouped
    assert len(batches)==sum(r['draft_count']+1 for r in result['rounds'])*4
    assert len({b['thread'] for b in batches})==1
    assert all(b['metadata_process_id'] is None for b in batches)
    # Prove submissions occur before each source segment's host graph replay.
    graph_ranges=[dict(r) for r in db.execute("SELECT start,end,text FROM NVTX_EVENTS WHERE text LIKE 'graph:%' ORDER BY start")]
    for b in batches:
        phase_name=f'phase:draft:R{b["round"]}:D{b["draft"]}' if b['source']=='draft_boundary' else f'phase:verify:R{b["round"]}:B'
        phase=next(p for p in phases if p['text']==phase_name or b['source']=='verify_boundary' and p['text'].startswith(phase_name))
        source=(b['target_segment']-1)%4
        graph=next(g for g in graph_ranges if phase['start']<=g['start']<phase['end'] and f':S{source}:' in g['text'])
        post_replay = (result['config'].get('predictive_verify_submit_after_replay', False)
                       and b['source'] == 'verify_boundary')
        if post_replay:
            assert graph['end'] <= b['start']
        else:
            assert b['end'] <= graph['start']
    summary=dict(weight_transfer_calls=len(transfers),weight_h2d_dma=len(dma),packed_bytes_per_dma=9*1024**2,
        weight_d2d_dma=len(commits),weight_d2d_commits=sum(r['kind']=='weight_commit' and r['committed'] for r in records),
        d2d_commits_without_captured_transfer=sum(r['transfer_id'] is None for r in commits),
        draft_batch_outcomes=dict(Counter(b['outcome'] for b in batches if b['source']=='draft_boundary')),
        verify_batch_outcomes=dict(Counter(b['outcome'] for b in batches if b['source']=='verify_boundary')),
        every_boundary_target_sequence_1_2_3_0=True,
        all_batches_main_thread=True,
        verify_batches_after_source_graph=bool(result['config'].get('predictive_verify_submit_after_replay', False)),
        every_batch_respects_configured_host_enqueue_order=True,
        all_weight_h2d_correlated=True,streaming_preserved=True)
    (folder/'attribution_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    (folder/'attributed_records.json').write_text(json.dumps(records,indent=2)+'\n')
    (folder/'nsys_diagnostics.json').write_text(json.dumps([dict(r) for r in db.execute('SELECT * FROM DIAGNOSTIC_EVENT')],indent=2)+'\n')
    db.close();return summary


def main():
    folder=HERE/'profile';summary={};accept={};totals={}
    for mode in ('off','on'):
        data=extract(folder,mode);summary[mode]=data['summary']
        rows,total=reconstruct(folder,mode,data['summary']);raw=json.loads((folder/f'{mode}.json').read_text())
        for row,step in zip(rows,raw['engine_step_traces'],strict=True):
            assert row['accepted_draft_tokens']==step['sequences'][0]['accepted_draft_tokens']
            row['acceptance_source']='engine_trace_validated_by_token_snapshots'
        csv_write(folder/f'{mode}_round_acceptance.csv',rows);accept[mode]=rows;totals[mode]=total
    (folder/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    (folder/'acceptance_validation.json').write_text(json.dumps(totals,indent=2)+'\n')
    pairs=candidates(accept);csv_write(folder/'all_full_k4_pairs.csv',pairs)
    selected=dict(largest_same_round=next(p for p in pairs if p['same_round_index']),
        largest_same_accepted=next(p for p in pairs if p['same_accepted_count']))
    all_four=[p for p in pairs if p['off_accepted']==p['on_accepted']==4]
    if all_four:selected['both_accept_4']=all_four[0]
    (folder/'selected_pairs.json').write_text(json.dumps(selected,indent=2)+'\n')
    attr=attribute(folder)
    print(json.dumps(dict(acceptance=totals,attribution=attr),indent=2))


if __name__=='__main__':main()
