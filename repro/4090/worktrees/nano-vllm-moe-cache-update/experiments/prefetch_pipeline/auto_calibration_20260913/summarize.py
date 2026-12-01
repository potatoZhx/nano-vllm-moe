"""Summarize the frozen six-process confirmation, keeping warmup controls separate."""
import csv
import json
from pathlib import Path
import statistics

HERE = Path(__file__).resolve().parent
GROUPS = dict(baseline=['confirm_0_baseline', 'confirm_5_baseline'],
              warm_control=['confirm_2_warm_control', 'confirm_3_warm_control'],
              calibrated_v16=['confirm_1_v16', 'confirm_4_v16'])


def main():
    summary, rows, configs, hashes = {}, [], {}, []
    for name, folders in GROUPS.items():
        results = [json.loads((HERE / folder / 'result.json').read_text()) for folder in folders]
        configs[name] = results[0]['config']
        learned_fields = {'draft_tpot_td_ms', 'draft_tpot_tv_ms'}
        assert ({k: v for k, v in results[0]['config'].items() if k not in learned_fields}
                == {k: v for k, v in results[1]['config'].items() if k not in learned_fields})
        for folder in folders:
            hashes.append(json.loads((HERE / folder / 'source_hashes.json').read_text()))
        all_rows = [r for result in results for r in result['requests']]
        first = [result['requests'][0]['tpot_ms'] for result in results]
        repeats = [r['tpot_ms'] for result in results for r in result['requests'][1:]]
        summary[name] = dict(processes=len(results), requests=len(all_rows),
            mean_tpot_ms=statistics.mean(r['tpot_ms'] for r in all_rows),
            first_request_ms=statistics.mean(first), repeated_request_ms=statistics.mean(repeats),
            process_means_ms=[statistics.mean(r['tpot_ms'] for r in result['requests']) for result in results],
            calibration_seconds=[r.get('calibration', {}).get('wall_seconds', 0) for r in results])
        for folder, result in zip(folders, results):
            for i, row in enumerate(result['requests']):
                assert row['generated_output_tokens'] == 64
                rows.append(dict(group=name, process=folder, request=i, tpot_ms=row['tpot_ms'],
                                 rounds=len(row['engine_step_traces']),
                                 accepted=sum(s['sequences'][0]['accepted_draft_tokens']
                                              for s in row['engine_step_traces'])))
    assert all(h == hashes[0] for h in hashes), 'Confirmation source snapshots differ'
    candidate = summary['calibrated_v16']['mean_tpot_ms']
    for baseline in ['baseline', 'warm_control']:
        summary['calibrated_v16'][f'reduction_vs_{baseline}_percent'] = (
            1 - candidate / summary[baseline]['mean_tpot_ms']) * 100
    summary['acceptance'] = dict(
        historical_reference_ms=25.628,
        below_historical_reference=candidate <= 25.628,
        no_regression_vs_contemporary_baseline=candidate <= summary['baseline']['mean_tpot_ms'],
        no_regression_vs_same_warmup_control=candidate <= summary['warm_control']['mean_tpot_ms'],
        identical_source_snapshots=True)
    summary['config_changes'] = {name: {key: dict(baseline=configs['baseline'][key], candidate=value)
        for key, value in cfg.items() if configs['baseline'][key] != value}
        for name, cfg in configs.items() if name != 'baseline'}
    (HERE / 'confirmation_summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    with (HERE / 'confirmation_requests.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
