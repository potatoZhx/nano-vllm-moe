"""Summarize the final ABBA trials and retain first/repeated-request results."""
import csv
import json
from pathlib import Path
import statistics

HERE = Path(__file__).resolve().parent
GROUPS = dict(baseline=['final_0_baseline', 'final_3_baseline'],
              candidate=['final_1_candidate', 'final_2_candidate'])


def main():
    summary, rows, configs, hashes = {}, [], {}, []
    for name, folders in GROUPS.items():
        results = [json.loads((HERE / folder / 'result.json').read_text()) for folder in folders]
        configs[name] = results[0]['config']
        learned = {'draft_tpot_td_ms', 'draft_tpot_tv_ms'}
        assert ({k: v for k, v in results[0]['config'].items() if k not in learned}
                == {k: v for k, v in results[1]['config'].items() if k not in learned})
        for folder in folders:
            assert json.loads((HERE / folder / 'exit.json').read_text())['code'] == 0
            hashes.append(json.loads((HERE / folder / 'source_hashes.json').read_text()))
        all_rows = [r for result in results for r in result['requests']]
        summary[name] = dict(processes=len(results), requests=len(all_rows),
            mean_tpot_ms=statistics.mean(r['tpot_ms'] for r in all_rows),
            first_request_ms=statistics.mean(r['requests'][0]['tpot_ms'] for r in results),
            repeated_request_ms=statistics.mean(r['tpot_ms'] for result in results for r in result['requests'][1:]),
            max_request_ms=max(r['tpot_ms'] for r in all_rows),
            process_means_ms=[statistics.mean(r['tpot_ms'] for r in result['requests']) for result in results],
            calibration_seconds=[r['calibration']['wall_seconds'] for r in results])
        for folder, result in zip(folders, results):
            for i, row in enumerate(result['requests']):
                assert row['generated_output_tokens'] == 64
                rows.append(dict(group=name, process=folder, request=i, tpot_ms=row['tpot_ms'],
                                 rounds=len(row['engine_step_traces']),
                                 accepted=sum(s['sequences'][0]['accepted_draft_tokens']
                                              for s in row['engine_step_traces'])))
    assert all(h == hashes[0] for h in hashes), 'Final source snapshots differ'
    candidate = summary['candidate']['mean_tpot_ms']
    summary['candidate']['reduction_vs_committed_config_percent'] = (
        1 - candidate / summary['baseline']['mean_tpot_ms']) * 100
    summary['acceptance'] = dict(target_ms=25.0, committed_baseline='1e0440b', historical_reference_ms=25.628,
        below_target=candidate <= 25.0,
        no_regression_vs_committed_config_control=candidate <= summary['baseline']['mean_tpot_ms'],
        no_regression_on_repeated_requests=(summary['candidate']['repeated_request_ms']
                                          <= summary['baseline']['repeated_request_ms']),
        identical_source_snapshots=True,
        scope='One 38-token prompt, fixed K=4, 64 output tokens; two independent processes per group.')
    summary['config_changes_vs_control'] = {key: dict(control=configs['baseline'][key], candidate=value)
        for key, value in configs['candidate'].items()
        if configs['baseline'][key] != value and key not in learned}
    (HERE / 'final_summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    with (HERE / 'final_requests.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
