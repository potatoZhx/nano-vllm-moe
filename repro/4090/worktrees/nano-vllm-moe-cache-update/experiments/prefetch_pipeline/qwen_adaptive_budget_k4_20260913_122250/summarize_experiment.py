#!/usr/bin/env python3
"""Build the consolidated result from immutable experiment artifacts."""
import csv
import json
from pathlib import Path
import statistics

HERE=Path(__file__).resolve().parent
OLD=HERE.parent/'qwen_incremental_k4_20260913_0320'
PAPER=HERE.parents[1]/'cache_update_optimization_20260911/plots/paper_plots/adaptive_budget_k4_20260913_122250'


def load(path):
    return json.loads(path.read_text())


def first_difference(reference,candidate):
    return next((i for i,(a,b) in enumerate(zip(reference,candidate)) if a!=b),None)


def main():
    latency=load(HERE/'latency/comparison.json')
    profile=load(HERE/'profile/comparison.json')
    acceptance=load(HERE/'profile/acceptance_validation.json')
    pair=load(HERE/'profile/selected_pairs.json')['both_accept_4']
    boundary=load(HERE/'profile/boundary_validation.json')
    on=load(HERE/'profile/on.json')
    calibration={(s['bucket'],s['segment']):s
                 for s in on['calibration']['runtime']['adaptive_verify']}
    final={(s['bucket'],s['segment']):s for s in on['online_costs']['adaptive_verify']}
    transitions=[]
    for key,end in sorted(final.items()):
        start=calibration[key]
        observations=end['observations']-start['observations']
        if observations:
            transitions.append(dict(bucket=key[0],segment=key[1],observations=observations,
                deadline_misses=end['late_count']-start['late_count'],
                dma_deadline_misses=end['dma_late_count']-start['dma_late_count'],
                capacity_start=start['last_capacity'],capacity_end=end['last_capacity'],
                multiplier_start=start['multiplier'],multiplier_end=end['multiplier']))
    batches=list(csv.DictReader((HERE/'profile/prefetch_batches.csv').open()))
    batch_summary={}
    for source in ('draft_boundary','verify_boundary'):
        selected=[r for r in batches if r['source']==source]
        batch_summary[source]=dict(batches=len(selected),
            experts=sum(int(r['submitted']) for r in selected),
            mean_experts=statistics.mean(int(r['submitted']) for r in selected),
            by_source_segment=[dict(segment=segment,
                batches=sum(int(r['source_segment'])==segment for r in selected),
                mean_submitted=statistics.mean(int(r['submitted']) for r in selected
                                               if int(r['source_segment'])==segment),
                mean_dma_busy_ms=statistics.mean(float(r['dma_busy_ms']) for r in selected
                                                 if int(r['source_segment'])==segment))
                for segment in range(4)])
    sequences=[]
    for folder in sorted((HERE/'latency').glob('[0-9]_*')):
        result=load(folder/'result.json')
        for request in result['requests']:
            sequences.append(dict(process=folder.name,mode=result['mode'],
                request=request['request_index'],tokens=request['generated_token_ids']))
    reference=next(row['tokens'] for row in sequences if row['mode']=='off')
    token_check=dict(reference='first OFF request',
        identical=sum(row['tokens']==reference for row in sequences),total=len(sequences),
        mismatches=[dict(process=row['process'],request=row['request'],
                         first_difference=first_difference(reference,row['tokens']))
                    for row in sequences if row['tokens']!=reference])
    counters=on['prefetch_counters']
    adaptive=dict(feedback_batches=int(counters['predictive_adaptive_verify_feedback_count']),
        capacity_mean=counters['predictive_adaptive_verify_capacity_sum']/counters['predictive_adaptive_verify_budget_count'],
        deadline_misses=int(counters['predictive_adaptive_verify_deadline_miss_count']),
        deadline_miss_fraction=counters['predictive_adaptive_verify_deadline_miss_count']/counters['predictive_adaptive_verify_feedback_count'],
        deadline_overrun_ms_total=counters['predictive_adaptive_verify_overrun_ms'],
        remaining_window_stops=int(counters['predictive_adaptive_verify_remaining_window_stop_count']),
        transitions=transitions)
    historical={}
    if OLD.exists():
        old_latency=load(OLD/'latency/comparison.json');old_profile=load(OLD/'profile/comparison.json')
        historical=dict(scope='Historical context only; different source/config and independent profiles.',
            on_latency_reduction_vs_incremental_percent={key:100*(1-latency['modes']['on'][key]/old_latency['modes']['on'][key])
                for key in ('all_requests_mean_ms','first_request_mean_ms','warmed_requests_mean_ms')},
            profile_on_change_vs_incremental_percent={key:100*(profile['modes']['on'][key]/old_profile['modes']['on'][key]-1)
                for key in ('full_verify_call_mean_ms','full_verify_cpu_expert_mean_ms',
                            'full_verify_h2d_dma_mean_ms','cpu_routes_per_full_verify')})
    result=dict(source=load(HERE/'initial_state.json'),latency=latency,profile=profile,
        acceptance=acceptance,adaptive=adaptive,batches=batch_summary,
        boundary=dict(weight_h2d_dma=boundary['attribution']['weight_h2d_dma'],
            weight_d2d_dma=boundary['attribution']['weight_d2d_dma'],
            premature_h2d_violations=len(boundary['premature_h2d_violations']),
            copies_checked=boundary['copies_checked_against_preceding_gpu_segment']),
        token_sequences=token_check,paper_pair=pair,historical_context=historical)
    (HERE/'analysis_summary.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
