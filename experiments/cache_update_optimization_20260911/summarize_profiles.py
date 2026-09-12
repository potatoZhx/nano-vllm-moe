"""Summarize completed paired runs without treating overlapping timers as additive."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path


def summarize(run):
    invocation = json.loads((run / 'invocation.json').read_text())
    profiles = sorted((run / 'result').glob('*_profiles/sample*.json'))
    totals = defaultdict(float)
    for path in profiles:
        for key, value in json.loads(path.read_text()).items():
            if isinstance(value, (int, float)):
                totals[key] += value
    rows = list(csv.DictReader((run / 'result/rows.csv').open()))
    config = json.loads((run / 'result/resolved_config.json').read_text())
    # Resolved config captures runtime allocation and is distinct from CLI args.
    if 'config' in config:
        config = config['config']
    draft = totals['spec_run_draft_calls']
    verify = totals['spec_run_verify_calls']
    observed = totals['model_predictive_cyclic_observed_layer_count']
    result = dict(
        run=run.name, profile=invocation['profile'],
        requests=len(rows), profiles=len(profiles),
        kv_blocks=config.get('num_kvcache_blocks'),
        draft_calls=draft, verify_calls=verify,
        accepted_tokens=totals['spec_accepted_tokens_total'],
        verify_cpu_routes=totals.get('model_verify_cpu_routes_sum'),
        verify_total_routes=totals.get('model_verify_pre_transfer_active_count_sum'),
        verify_cpu_route_fraction=(totals['model_verify_cpu_routes_sum'] /
                                  totals['model_verify_pre_transfer_active_count_sum']
                                  if totals.get('model_verify_pre_transfer_active_count_sum') else None),
        verify_cpu_experts=totals.get('model_verify_realized_cpu_expert_count_sum'),
        transfer_enqueue_host_ms=totals.get('model_prefetch_transfer_enqueue_ms'),
        published_gib=totals['model_prefetch_published_bytes'] / 2**30,
        draft_collect_ms_per_call=totals['model_run_draft_metadata_collect_ms'] / max(1, draft),
        verify_collect_ms_per_call=totals['model_run_verify_kt_hybrid_metadata_collect_ms'] / max(1, verify),
        draft_rank_ms_per_call=totals['model_draft_segment_indexed_rank_ms'] / max(1, draft),
        verify_rank_ms_per_call=totals['model_verify_segment_prefetch_rank_ms'] / max(1, verify),
        draft_victim_ms=totals['model_draft_segment_indexed_victim_select_ms'],
        verify_victim_ms=totals['model_verify_segment_prefetch_victim_select_ms'],
        target_wait_enqueued=totals.get('model_direct_active_prefetch_target_wait_enqueued_count'),
        entry_drain_ms=totals['model_direct_active_prefetch_drain_ms'],
        entry_drain_ticket_syncs=totals['model_draft_segment_indexed_prefetch_drain_count'],
        publication_host_ms=totals['model_direct_active_prefetch_publish_ms'],
        signal_admission_checks=totals['model_predictive_cyclic_signal_admission_checks'],
        signal_admission_rejects=totals['model_predictive_cyclic_signal_admission_rejects'],
        mean_observed_confidence=totals['model_predictive_cyclic_observed_confidence_sum'] / observed if observed else None,
    )
    result['metadata'] = {
        phase: {
            suffix: totals.get(f'model_run_{phase}_metadata_{suffix}')
            for suffix in ('wait_ms', 'collect_ms', 'observe_ms', 'observe_call_ms',
                           'history_publish_ms', 'async_turnaround_ms', 'buffer_host_reuse_wait_ms',
                           'runtime_lock_wait_ms', 'runtime_lock_hold_ms',
                           'candidate_snapshot_capture_ms', 'candidate_snapshot_build_ms', 'candidate_snapshot_swap_ms',
                           'candidate_snapshot_reused_candidates', 'candidate_snapshot_cloned_candidates')
        }
        for phase in ('draft', 'verify_kt_hybrid')
    }
    result['candidate_cursor_ms'] = totals.get('model_predictive_candidate_cursor_ms')
    result['candidate_cursor_count'] = totals.get('model_predictive_candidate_cursor_count')
    result['draft_boundary_lock_wait_ms'] = totals.get('model_draft_boundary_runtime_lock_wait_ms')
    result['actual_draft_source_versions'] = {
        relation: totals.get(f'model_predictive_cyclic_draft_submit_draft_{relation}_count')
        for relation in ('previous_call', 'current_call', 'older_call', 'future_call')
    }
    result['verify_stats_host_ms'] = totals.get('model_verify_metadata_profile_async_loop_ms')
    result['worker_yield_count'] = totals.get('model_prefetch_metadata_worker_yield_count')
    result['history_backfill_submissions'] = totals.get('model_predictive_cyclic_draft_submit_history_backfill_count')
    result['history_observe_expired_candidates'] = totals.get('model_predictive_cyclic_history_observe_expired_candidate_count')
    result['admission_pruned_candidates'] = {
        phase: totals.get(f'model_predictive_cyclic_{phase}_admission_pruned_candidate_count')
        for phase in ('draft', 'verify')
    }
    result['actual_prefetch_sources'] = {
        phase: {
            source: totals.get(f'model_predictive_cyclic_{phase}_submit_{source}_count')
            for source in ('draft_live', 'verify_history', 'prefill_history',
                           'verify_latest_layer', 'verify_latest_expert')
        }
        for phase in ('draft', 'verify')
    }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('batch', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    runs = []
    for item in json.loads((args.batch / 'commands.json').read_text()):
        # Permit moving an archived batch without requiring original paths.
        run = args.batch / Path(item['output']).name
        exit_path = run / 'exit.json'
        if exit_path.exists() and json.loads(exit_path.read_text())['valid_performance_run']:
            runs.append(summarize(run))
    result = dict(
        caution='CPU timers can overlap and include enqueue or worker waits; do not sum them as critical-path GPU time. Published bytes count enqueued prefetch weight publications, not total PCIe traffic or uniquely useful transfers. Missing counters are null, not proof of zero events. Actual prefetch source counters count successful submissions; freshness is against the latest started verify (previous round during draft, possibly current round during verify). A fresh layer can still supply a decayed older expert.',
        runs=runs,
    )
    rendered = json.dumps(result, indent=2) + '\n'
    if args.output:
        args.output.write_text(rendered)
    print(rendered, end='')


if __name__ == '__main__':
    main()
