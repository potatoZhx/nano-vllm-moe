"""Validate the measured trace and summarize interval unions (not busy time)."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import statistics
import sys
import tomllib

ROOT = next(p for p in Path(__file__).resolve().parents if (p / 'nanovllm').is_dir())
sys.path.insert(0, str(ROOT / 'experiments/prefetch_pipeline/files/scripts/prefetch_pipeline'))
from plot import validate


def merge(events):
    intervals = []
    for start, end in sorted((e['start_ms'], e['end_ms']) for e in events):
        if intervals and start <= intervals[-1][1]:
            intervals[-1][1] = max(intervals[-1][1], end)
        else:
            intervals.append([start, end])
    return intervals


def duration(intervals):
    return sum(end - start for start, end in intervals)


def overlap(a, b):
    return sum(max(0., min(a1, b1) - max(a0, b0))
               for a0, a1 in a for b0, b1 in b)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    args = parser.parse_args()
    data = json.loads(args.input.read_text())
    validate(data)
    assert data['synthetic'] is False
    summary = {'source': str(args.input), 'synthetic': False, 'cases': []}
    profile = tomllib.loads((ROOT / 'configs/models/qwen3-30b-a3b.toml').read_text())['values']
    profile_diffs = {}
    for case in data['cases']:
        assert case['synthetic'] is False
        assert case['round_index'] == 2 and case['k'] == 9
        cfg = case['resolved_config']
        differences = {k: {'profile': value, 'actual': cfg[k]}
                       for k, value in profile.items() if value != cfg[k]}
        expected = {'spec_enable_prefetch': {'profile': True, 'actual': False}} if case['mode'] == 'off' else {}
        assert differences == expected, differences
        profile_diffs[case['mode']] = differences
        assert cfg['spec_enable_prefetch'] == (case['mode'] == 'on')
        assert cfg['draft_stop_policy'] == 'tpot'
        assert cfg['draft_tpot_stop_rule'] == 'model_free_boundary'
        assert cfg['acceptance_predictor_enabled'] is True
        assert cfg['engine_profile'] is False
        assert cfg['gpu_memory_utilization'] == 0.99
        assert cfg['max_num_seqs'] == 1 and cfg['max_num_batched_tokens'] == 16384
        assert cfg['max_model_len'] == 4096
        assert cfg['heterogeneous_slots_per_layer'] == 40
        assert cfg['cpu_expert_execution_enabled'] is True
        assert case['overrides'] == {'max_num_seqs': 1, 'cpu_expert_execution_enabled': True,
                                     'spec_enable_prefetch': case['mode'] == 'on'}
        assert cfg['tensor_parallel_size'] == 1
        assert case['collected_rounds'] > case['round_index']
        for e in case['raw_events']:
            assert all(math.isfinite(e[k]) for k in ('start_ms', 'end_ms'))
            assert e['end_ms'] >= e['start_ms']
        counts = Counter(e['kind'] for e in case['events'])
        assert 1 <= counts['draft'] <= case['k'] and counts['verify'] == 1
        assert all(e['round_id'] == case['round_index']
                   for e in case['events'] if e['lane'] == 'compute')
        lanes = {lane: merge(e for e in case['events'] if e['lane'] == lane)
                 for lane in ('compute', 'h2d', 'cpu')}
        kinds = {kind: merge(e for e in case['events'] if e['kind'] == kind)
                 for kind in ('draft', 'verify')}
        rounds = [e['end_ms'] - e['start_ms'] for e in case['raw_events'] if e['kind'] == 'round']
        assert len(rounds) == case['collected_rounds']
        row = dict(mode=case['mode'], duration_ms=case['duration_ms'],
            event_counts=dict(counts), raw_event_count=len(case['raw_events']),
            lane_union_ms={lane: duration(spans) for lane, spans in lanes.items()},
            phase_union_ms={kind: duration(spans) for kind, spans in kinds.items()},
            compute_h2d_overlap_ms=overlap(lanes['compute'], lanes['h2d']),
            draft_h2d_overlap_ms=overlap(kinds['draft'], lanes['h2d']),
            verify_h2d_overlap_ms=overlap(kinds['verify'], lanes['h2d']),
            cpu_operations=dict(Counter(e.get('operation') for e in case['events'] if e['lane'] == 'cpu')),
            clipped_event_count=sum(e['clipped'] for e in case['events']),
            collected_rounds=case['collected_rounds'],
            instrumented_round_median_ms=statistics.median(rounds),
            output_token_counts=[len(o['token_ids']) for o in case['outputs']])
        assert row['output_token_counts'] == [64]
        summary['cases'].append(row)
    off = next(c for c in data['cases'] if c['mode'] == 'off')
    on = next(c for c in data['cases'] if c['mode'] == 'on')
    assert off['seed'] == on['seed'] and off['git_commit'] == on['git_commit']
    summary['resolved_config_differences'] = {
        k: {'off': off['resolved_config'].get(k), 'on': on['resolved_config'].get(k)}
        for k in sorted(set(off['resolved_config']) | set(on['resolved_config']))
        if off['resolved_config'].get(k) != on['resolved_config'].get(k)}
    summary['same_generated_tokens'] = off['outputs'][0]['token_ids'] == on['outputs'][0]['token_ids']
    summary['profile_validation'] = {'model_profile_keys_checked': len(profile), 'differences': profile_diffs}
    summary['selected_round_duration_reduction_percent'] = 100 * (1 - on['duration_ms'] / off['duration_ms'])
    summary['interpretation'] = (
        'One instrumented round per mode with dynamic K <= 9; actual draft counts may differ. '
        'Interval unions and overlap are execution envelopes, '
        'not kernel/DMA/CPU busy time or uninstrumented TPOT. CPU graph callbacks are not captured.')
    output = args.input.parent / 'analysis.json'
    output.write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
