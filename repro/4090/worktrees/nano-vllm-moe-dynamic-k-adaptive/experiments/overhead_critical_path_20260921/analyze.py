"""Audit the full ABBA and emit publication-sized tables and detailed evidence."""
from collections import defaultdict,Counter
import csv
import hashlib
import json
from pathlib import Path
import statistics
import sys

from accounting import exclusive,percentiles,GROUPS,LABELS,AUX

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'results/overhead_critical_path_20260921'
FORMAL=OUT/'complete'


def read(path):return json.loads(path.read_text())
def save(path,obj):path.write_text(json.dumps(obj,indent=2)+'\n')


def main():
    plan=read(FORMAL/'plan.json')
    cases={};all_requests=[];sources=[FORMAL/'plan.json',Path(__file__),Path(__file__).with_name('accounting.py')]
    totals={g:dict(count=0,host_ms=0.,exposed_ms=0.) for g in GROUPS}
    detail=defaultdict(lambda:dict(host=[],exposed=[],inclusive_host=[],inclusive_gpu=[]))
    probes=[];transfer=dict(count=0,bytes=0,stream_span_ms=0.)
    requests=[];outliers=[]
    first_round=dict(exposed_ms=0.,metadata_lock_exposed_ms=0.,windows=0)
    for case in plan['sequence'][:4]:
        folder=FORMAL/case
        assert read(folder/'status.json')['state']=='complete'
        summary=read(folder/'summary.json');protocol=read(folder/'protocol.json')
        assert summary['source_hashes_unchanged']
        assert all(protocol['scripts'][p]==h for p,h in plan['measurement_script_hashes'].items())
        cfg=read(folder/'resolved_config.json')
        assert cfg['predictive_segment_direct_active_mode']=='all'
        assert cfg['heterogeneous_slots_per_layer']==42 and cfg['prefetch_staging_slots_per_layer']==0
        assert cfg['predictive_verify_submit_after_replay'] and not cfg['engine_profile_cuda_sync']
        is_events='events' in case
        floors=read(folder/'probe_validation.json') if is_events else []
        floor=statistics.median(e['gpu_span_ms'] for e in floors if e['name']=='empty') if is_events else None
        probes+=floors
        rr=[]
        for i in range(plan['samples']):
            rp=folder/f'request_{i:03d}.json';ip=folder/f'intervals_{i:03d}.json';tp=folder/f'trace_{i:03d}.json'
            r,entries,traces=read(rp),read(ip),read(tp)
            sources.extend([rp,ip,tp])
            assert r['sample_id']==protocol['prompts'][i]['id']
            assert r['generated_output_tokens']==plan['output_tokens'] and r['decode_token_intervals']==plan['output_tokens']-1
            assert r['rounds']==len(traces)
            assert r['accepted']+r['rounds']+1==plan['output_tokens']
            assert r['drafted']==sum(int(t['sequences'][0]['drafted_tokens']) for t in traces)
            r['case']=case
            rr.append(r)
            if not is_events:
                assert not entries
                continue
            xx=exclusive(entries)
            counts=Counter(e['name'] for e in xx)
            for n in ['decision','acceptance_gpu','entropy_gpu','estimator_input','acceptance_readback','signal_processing','step_prepare']:
                assert counts[n]==r['drafted'],(case,i,n)
            for n in ['round_setup','request_state','cost_feedback']:
                assert counts[n]==r['rounds'],(case,i,n)
            # A final-token round can have K=0 and no draft prefetch state.
            assert counts['verify_entry_wait']==sum(int(t['sequences'][0]['drafted_tokens'])>0 for t in traces)
            bygroup={g:dict(count=0,host_ms=0.,exposed_ms=0.) for g in GROUPS}
            for e in xx:
                g=bygroup[e['group']]
                g['count']+=1;g['host_ms']+=e['host_exclusive_ms'];g['exposed_ms']+=e['exposed_raw_ms']
                d=detail[e['name']]
                d['host'].append(e['host_exclusive_ms']);d['exposed'].append(e['exposed_raw_ms'])
                d['inclusive_host'].append(e['host_ms']);d['inclusive_gpu'].append(e['gpu_span_ms'])
                if e['round']==0:
                    first_round['exposed_ms']+=e['exposed_raw_ms'];first_round['windows']+=1
                    if e['name']=='metadata_lock_wait':first_round['metadata_lock_exposed_ms']+=e['exposed_raw_ms']
                if e['exposed_raw_ms']>5:
                    outliers.append(dict(case=case,sample_index=i,round=e['round'],name=e['name'],
                        host_exclusive_ms=e['host_exclusive_ms'],exposed_ms=e['exposed_raw_ms']))
            for g in GROUPS:
                for key in totals[g]:totals[g][key]+=bygroup[g][key]
            exposed=sum(g['exposed_ms'] for g in bygroup.values())
            assert exposed<r['decode_sec']*1000
            assert sum(g['host_ms'] for g in bygroup.values())<r['decode_sec']*1000
            requests.append(dict(case=case,sample_index=i,sample_id=r['sample_id'],
                tokens=r['decode_token_intervals'],rounds=r['rounds'],drafted=r['drafted'],tpot_ms=r['tpot_ms'],
                groups=bygroup,exposed_ms=exposed,exposed_ms_per_token=exposed/r['decode_token_intervals'],
                exposed_decode_pct=exposed/(r['decode_sec']*10),empty_median_ms=floor))
            for e in entries:
                if e['name']==AUX:
                    transfer['count']+=1;transfer['bytes']+=e['meta']['bytes'];transfer['stream_span_ms']+=e['gpu_span_ms']
        decode_ms=sum(r['decode_sec'] for r in rr)*1000;tokens=sum(r['decode_token_intervals'] for r in rr)
        cases[case]=dict(tpot_ms=decode_ms/tokens,decode_ms=decode_ms,tokens=tokens,requests=rr,
            rounds=sum(r['rounds'] for r in rr),drafted=sum(r['drafted'] for r in rr),
            calibration_seconds=read(folder/'calibration.json')['wall_seconds'],
            calibration_draft_ms=read(folder/'calibration.json')['draft_ms'],
            empty_median_ms=floor)
        all_requests+=rr
        sources.extend(folder/name for name in ['protocol.json','resolved_config.json','summary.json','calibration.json','status.json'])
        if is_events:sources.extend(folder/name for name in ['instrumentation.json','probe_validation.json','instrumented_policy.py'])
    timed=[r for r in all_requests if 'events' in r['case']]
    controls=[r for r in all_requests if 'control' in r['case']]
    tokens=sum(r['decode_token_intervals'] for r in timed);decode_ms=sum(r['decode_sec'] for r in timed)*1000
    rounds=sum(r['rounds'] for r in timed)
    rows=[]
    totals['total']={k:sum(g[k] for g in totals.values()) for k in ['count','host_ms','exposed_ms']}
    for name,g in totals.items():
        rows.append(dict(component=name,label=LABELS[name],**g,
            host_ms_per_token=g['host_ms']/tokens,exposed_ms_per_token=g['exposed_ms']/tokens,
            host_ms_per_round=g['host_ms']/rounds,exposed_ms_per_round=g['exposed_ms']/rounds,
            exposed_decode_pct=g['exposed_ms']/decode_ms*100))
    control_tpot=sum(r['decode_sec'] for r in controls)*1000/sum(r['decode_token_intervals'] for r in controls)
    perturbation=(decode_ms/tokens/control_tpot-1)*100
    comparisons=[]
    for a,b in [('0_control','1_events'),('2_events','3_control'),('1_events','2_events')]:
        pairs=list(zip(cases[a]['requests'],cases[b]['requests']))
        comparisons.append(dict(first=a,second=b,identical_outputs=sum(x['outputs_digest']==y['outputs_digest'] for x,y in pairs),
            identical_k_histograms=sum(x['chosen_k']==y['chosen_k'] for x,y in pairs),requests=len(pairs),
            request_tpot_relative_pct=[(y['tpot_ms']/x['tpot_ms']-1)*100 for x,y in pairs]))
    counters={}
    for name in ['prefetch_submitted_bytes','metadata_offload_ms','metadata_offload_enqueue_ms',
        'metadata_offload_transfer_wait_ms','metadata_offload_collect_ms','metadata_offload_observe_ms',
        'direct_active_prefetch_sync_wait_ms','direct_active_prefetch_target_wait_enqueued_count']:
        counters[name]=sum(r['prefetch_after'].get(name,0)-r['prefetch_before'].get(name,0) for r in timed)
    result=dict(protocol=plan,measured_requests=len(timed),decode_tokens=tokens,decode_ms=decode_ms,
        rounds=rounds,drafted=sum(r['drafted'] for r in timed),
        normalization=dict(kind='Amortized per generated decode token, not per round or per proposed draft token',
            generated_decode_tokens=tokens,speculative_rounds=rounds,
            accepted_draft_tokens=sum(r['accepted'] for r in timed),
            generated_decode_tokens_per_round=tokens/rounds,
            per_token='sum(scope time) / sum(generated output tokens - 1)',
            per_round='sum(scope time) / sum(speculative rounds)',
            per_evaluation='sum(decision host time) / number of draft-token evaluations'),
        table=rows,control_tpot_ms=control_tpot,events_tpot_ms=decode_ms/tokens,events_vs_control_pct=perturbation,
        cases={k:{kk:vv for kk,vv in v.items() if kk!='requests'} for k,v in cases.items()},
        comparisons=comparisons,requests=requests,detail={k:{m:percentiles(v) for m,v in d.items()} for k,d in detail.items()},
        probes=dict(empty_gpu_ms=percentiles([e['gpu_span_ms'] for e in probes if e['name']=='empty']),
            validations=[{k:v for k,v in e.items() if k in ['name','host_ms','gpu_span_ms']} for e in probes if e['name']!='empty']),
        transfer=transfer,request_counter_deltas=counters,
        first_decode_round=first_round,
        largest_exposed_windows=sorted(outliers,key=lambda r:r['exposed_ms'],reverse=True)[:20],
        semantics=dict(exposure='Raw elapsed compute-stream event windows with nested spans subtracted, including observation costs; not a causal removal experiment.',
            host='Exclusive foreground wall time, excluding nested probe wrappers; transfer enqueue belongs to the calling submission.',
            transfer='Auxiliary transfer-stream event spans include queue waits; not pure DMA or end-to-end latency.',
            counters='Before/after request deltas include prefill; do not add these resource counters to decode-only table.',
            scope='Named Dynamic-K / estimator / predictive cache management. General token/KV/scheduler bookkeeping and common LM head/sampler are outside the subtotal.',
            denominator='Same instrumented requests, sum(output tokens - 1), excluding prefill, initialization, calibration and request-boundary drain.',
            sensitivity='Live independent-process ABBA; timing can change calibration, K, cache and output trajectories. Difference is not pure probe cost.',
            floor='No floor subtraction in primary table. Empty probes provide a scale, not an unbiased correction. Native weight waits may change when observation delays submission/consumption.'))
    save(OUT/'analysis.json',result)
    with (OUT/'overhead_table.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    save(OUT/'analysis_manifest.json',{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources})
    save(OUT/'per_request.json',requests)
    render(rows,result)
    print(json.dumps({k:result[k] for k in ['measured_requests','rounds','drafted','events_tpot_ms','control_tpot_ms','events_vs_control_pct','table']},indent=2))


def render(rows,result):
    lines=[r'\begin{table}[t]',r'\centering',r'\caption{Runtime overhead of direct-active decoding. Times are amortized ms per generated decode token (first token excluded); $E/T$ is relative to instrumented decode time.}',
        r'\label{tab:overhead}',r'\setlength{\tabcolsep}{3pt}',r'\small',r'\begin{tabular}{lrrr}',r'\toprule',
        r'Component & Host & Exposed $E$ & $E/T$ \\',r'\midrule']
    for r in rows:
        if r['component']=='total':lines.append(r'\midrule')
        lines.append(f"{r['label']} & {r['host_ms_per_token']:.3f} & {r['exposed_ms_per_token']:.3f} & {r['exposed_decode_pct']:.2f}\\% \\\\")
    lines += [r'\bottomrule',r'\end{tabular}',r'\vspace{2pt}',r'\parbox{\columnwidth}{\scriptsize Host: exclusive foreground wall time. Exposed: compute-stream gaps and auxiliary GPU work, retaining probe costs; nested intervals counted once. The subtotal excludes common decoding work and is not a removable TPOT penalty.}',r'\end{table}']
    (OUT/'overhead_table.tex').write_text('\n'.join(lines)+'\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(3.5,2.28));ax.axis('off')
    data=[[r['label'],f"{r['host_ms_per_token']:.3f}",f"{r['exposed_ms_per_token']:.3f}",f"{r['exposed_decode_pct']:.2f}%"] for r in rows]
    table=ax.table(cellText=data,colLabels=['Component','Host','Exposed','E / T'],loc='upper center',
        colWidths=[.51,.15,.17,.17],cellLoc='right',colLoc='right',bbox=[0,.16,1,.84])
    table.auto_set_font_size(False);table.set_fontsize(6.8)
    for (row,col),cell in table.get_celld().items():
        cell.set_linewidth(0)
        if col==0:cell.set_text_props(ha='left')
        if row==0 or row==len(rows):
            cell.set_text_props(weight='bold');cell.set_facecolor('#edf2f7')
    ax.text(0,.095,'Amortized ms / generated decode token (first excluded).',fontsize=6,transform=ax.transAxes)
    ax.text(0,.045,'Probe costs retained; subtotal is not removable TPOT loss.',fontsize=6,transform=ax.transAxes)
    fig.subplots_adjust(left=.025,right=.975,top=.98,bottom=.01)
    fig.savefig(OUT/'overhead_table.pdf');fig.savefig(OUT/'overhead_table.png',dpi=250);plt.close(fig)


if __name__=='__main__':main()
