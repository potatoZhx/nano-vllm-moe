"""Join recorded batch/expert IDs to CUPTI DMA by host-thread correlation."""
from collections import Counter, defaultdict
import argparse
import json
from pathlib import Path
import sqlite3
import sys

HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE.parent))
from analyze import csv_write, duration, extract


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory',nargs='?',type=Path,default=HERE/'diagnostic')
    folder=parser.parse_args().directory.resolve()
    result = json.loads((folder/'on.json').read_text())
    records = result['prefetch_audit']
    by_id = {r['id']: r for r in records}
    db = sqlite3.connect(f'file:{folder/"on.sqlite"}?mode=ro', uri=True)
    db.row_factory = sqlite3.Row
    origin = db.execute("SELECT start FROM NVTX_EVENTS WHERE text='round:R0'").fetchone()[0]
    for n in db.execute("SELECT start,end,text,globalTid FROM NVTX_EVENTS WHERE text LIKE 'audit:%'"):
        record = by_id[int(n['text'].split(':')[-1])]
        record.update(start=n['start'], end=n['end'], thread=n['globalTid'],
                      start_ms=(n['start']-origin)/1e6, end_ms=(n['end']-origin)/1e6)
    runtime = {r['correlationId']: dict(r) for r in db.execute('SELECT * FROM CUPTI_ACTIVITY_KIND_RUNTIME')}
    names = dict(db.execute('SELECT id,value FROM StringIds'))
    copies = [dict(r) for r in db.execute('SELECT * FROM CUPTI_ACTIVITY_KIND_MEMCPY ORDER BY start')]
    phases = [dict(r) for r in db.execute("SELECT start,end,text FROM NVTX_EVENTS WHERE text LIKE 'phase:%' ORDER BY start")]
    transfers = [r for r in records if r['kind']=='transfer']
    batches = [r for r in records if r['kind']=='batch']
    copy_rows = []
    for t in transfers:
        matched = [c for c in copies if c['copyKind']==1 and c['correlationId'] in runtime
                   and runtime[c['correlationId']]['globalTid']==t['thread']
                   and t['start']<=runtime[c['correlationId']]['start']<=runtime[c['correlationId']]['end']<=t['end']]
        assert sorted(c['bytes'] for c in matched)==[3*1024**2, 6*1024**2], (t, matched)
        assert sum(c['bytes'] for c in matched)==t['bytes']
        batch = by_id[t['batch_id']]
        t['dma_start_ms'] = (min(c['start'] for c in matched)-origin)/1e6
        t['dma_end_ms'] = (max(c['end'] for c in matched)-origin)/1e6
        for c in matched:
            p = next((p['text'] for p in phases if p['start']<=c['start']<p['end']), 'between_calls_or_drain')
            api = runtime[c['correlationId']]
            copy_rows.append(dict(transfer_id=t['id'], batch_id=t['batch_id'],
                source=batch['source'], source_round=batch['round'], source_draft=batch['draft'],
                source_frontier=batch['frontier'], target_segment=batch['target_segment'],
                layer=t['layer'], expert=t['expert'], bytes=c['bytes'], stream=c['streamId'],
                correlation=c['correlationId'],
                host_api_start_ms=(api['start']-origin)/1e6, host_api_end_ms=(api['end']-origin)/1e6,
                dma_start_ms=(c['start']-origin)/1e6, dma_end_ms=(c['end']-origin)/1e6,
                dma_duration_ms=(c['end']-c['start'])/1e6, actual_phase_at_dma_start=p))
    assert len({r['correlation'] for r in copy_rows})==len(copy_rows)
    all_weight_copies = [c for c in copies if c['copyKind']==1 and c['bytes'] in (3*1024**2,6*1024**2)]
    assert {c['correlationId'] for c in all_weight_copies}=={r['correlation'] for r in copy_rows}
    csv_write(folder/'prefetch_dma.csv', copy_rows)
    batch_rows = []
    for batch in batches:
        dma = [c for c in copy_rows if c['batch_id']==batch['id']]
        assert len(dma)==batch['submitted']*2
        batch_rows.append(dict(batch_id=batch['id'], source=batch['source'], round=batch['round'],
            draft=batch['draft'], step=batch['step'], frontier=batch['frontier'], target_segment=batch['target_segment'],
            metadata_process_id=batch['metadata_process_id'], submitted=batch['submitted'], outcome=batch['outcome'],
            adaptive_budget=batch['adaptive_budget'], inflight_before=batch['inflight_before'],
            candidate_entries=sum(x['entries'] for x in batch['indexes']),
            eligible_candidates=sum(x['returned'] for x in batch['indexes']),
            host_start_ms=batch['start_ms'], host_end_ms=batch['end_ms'],
            dma_first_ms=min((c['dma_start_ms'] for c in dma), default=None),
            dma_last_ms=max((c['dma_end_ms'] for c in dma), default=None),
            dma_busy_ms=duration([(c['dma_start_ms'], c['dma_end_ms']) for c in dma]),
            actual_dma_phases=';'.join(dict.fromkeys(c['actual_phase_at_dma_start'] for c in dma))))
    csv_write(folder/'prefetch_batches.csv', batch_rows)
    metadata_rows = []
    for m in records:
        if m['kind']!='metadata_offload' or m['mode']!='draft':
            continue
        ps = [p for p in records if p['kind']=='metadata_process' and p['metadata_id']==m['id']]
        assert len(ps)==1 and ps[0]['processed']
        p = ps[0]
        offload_copies = [c for c in copies if c['copyKind']==2 and c['correlationId'] in runtime
                          and runtime[c['correlationId']]['globalTid']==m['thread']
                          and m['start']<=runtime[c['correlationId']]['start']<=runtime[c['correlationId']]['end']<=m['end']]
        assert sum(c['bytes'] for c in offload_copies)==m['bytes']
        d2h_end = (max(c['end'] for c in offload_copies)-origin)/1e6
        waits = [r for r in runtime.values() if r['globalTid']==p['thread']
                 and p['start']<=r['start']<=r['end']<=p['end']
                 and names[r['nameId']].startswith('cudaEventSynchronize')]
        related = [b for b in batch_rows if b['metadata_process_id']==p['id']]
        assert len(related)==1 or p['stale_submit']
        bs = related[0] if related else {}
        metadata_rows.append(dict(metadata_id=m['id'], round=m['round'], draft=m['draft'], step=m['step'],
            segment=m['layer_start']//12, layer_start=m['layer_start'], layer_end=m['layer_end'],
            enqueue_start_ms=m['start_ms'], enqueue_end_ms=m['end_ms'],
            worker_start_ms=p['start_ms'], worker_end_ms=p['end_ms'],
            metadata_d2h_end_ms=d2h_end,
            metadata_d2h_busy_ms=duration([(c['start'],c['end']) for c in offload_copies])/1e6,
            worker_start_minus_d2h_end_ms=p['start_ms']-d2h_end,
            metadata_event_sync_api_ms=sum(r['end']-r['start'] for r in waits)/1e6,
            # This is dispatch delay; processing span additionally includes its original event wait.
            enqueue_to_worker_start_ms=p['start_ms']-m['end_ms'],
            batch_id=bs.get('batch_id'), submitted=bs.get('submitted',0),
            target_segment=bs.get('target_segment'), outcome=bs.get('outcome','stale_metadata')))
    csv_write(folder/'draft_metadata_chain.csv', metadata_rows)
    per_round = defaultdict(list)
    for m in metadata_rows:
        per_round[(m['round'],m['draft'])].append(m['segment'])
    assert all(sorted(x)==[0,1,2,3] for x in per_round.values())
    draft_batches = [b for b in batches if b['source']=='draft_boundary']
    zero_details = Counter()
    for b in draft_batches:
        if b['submitted']:continue
        counts = Counter()
        for index in b['indexes']: counts.update(index['filter_counts'])
        if not sum(counts.values()):
            reason = 'first_draft_S0_queries_empty_S3' if b['draft']==1 and b['frontier']==11 else 'empty_target_index'
        elif counts['inflight']==sum(counts.values()): reason = 'all_target_candidates_already_inflight'
        else: reason = 'other_filtered_candidates'
        zero_details[reason] += 1
    report = dict(
        rounds=len(result['rounds']), draft_calls=sum(r['draft_count'] for r in result['rounds']),
        draft_metadata_hooks=len(metadata_rows), draft_submit_calls=len(draft_batches),
        draft_outcomes=dict(Counter(b['outcome'] for b in draft_batches)),
        zero_submit_details=dict(zero_details),
        first_draft_outcomes=dict(Counter(b['outcome'] for b in draft_batches if b['draft']==1)),
        first_draft_empty_boundaries=[dict(round=b['round'], frontier=b['frontier'],
            target=b['target_segment'], indexes=b['indexes']) for b in draft_batches if b['draft']==1 and not b['submitted']],
        submitted_experts_by_source=dict(Counter({source:sum(b['submitted'] for b in batches if b['source']==source)
                                                  for source in {b['source'] for b in batches}})),
        transfer_calls=len(transfers), weight_dma_events=len(copy_rows),
        metadata_four_segments_per_draft=True, all_recorded_weight_dma_uniquely_attributed=True,
        engine_step_traces_exported=len(result['engine_step_traces']),
        note='Diagnostic rerun with added Python probes. It cannot establish the exact skip reason in an older trace or replace an unprofiled benchmark.')
    (folder/'attribution_summary.json').write_text(json.dumps(report, indent=2)+'\n')
    (folder/'attributed_records.json').write_text(json.dumps(records, indent=2)+'\n')
    db.close()
    d = extract(folder, 'on')
    (folder/'summary.json').write_text(json.dumps({'on':d['summary']},indent=2)+'\n')
    sys.path.append(str(HERE.parent/'round_analysis_20260911_0929'))
    from analyze_rounds import reconstruct
    acceptance, totals = reconstruct(folder, 'on', d['summary'])
    for row, trace in zip(acceptance, result['engine_step_traces'], strict=True):
        assert trace['verify_call_index']==row['round']
        assert len(trace['sequences'])==1
        seq=trace['sequences'][0]
        assert seq['accepted_draft_tokens']==row['accepted_draft_tokens']
        assert seq['drafted_tokens']==row['draft_count']
        row['acceptance_source']='engine_step_trace_verified_by_saved_token_snapshots'
    csv_write(folder/'round_acceptance.csv',acceptance)
    totals['engine_counts_match_snapshot_reconstruction']=True
    (folder/'acceptance_validation.json').write_text(json.dumps(totals,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='first_draft_empty_boundaries'},indent=2))


if __name__=='__main__':
    main()
