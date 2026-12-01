"""Offline full-call/segment summary and all-round acceptance figures."""
from collections import Counter
import csv
import json
from pathlib import Path
import sqlite3
import statistics

from acceptance import reconstruct, plot_acceptance
from analyze import plot_segments

HERE = Path(__file__).resolve().parent


def main():
    import matplotlib
    matplotlib.use('Agg')
    folder = HERE / 'profile'
    summary = json.loads((folder / 'summary.json').read_text())
    report = dict(scope='Independent first-request Nsight diagnostics; full K=4 rounds only, including R0; tails excluded. Resource times overlap and are not additive.', modes={})
    acceptance = {}
    diagnostics = {}
    for mode, data in summary.items():
        acceptance[mode], _ = reconstruct(folder, mode, data)
        full = {r['round'] for r in acceptance[mode] if r['draft_count'] == 4}
        phases = [r for r in data['phase_rows'] if r['phase'] == 'verify' and r['round'] in full]
        segments = [r for r in data['segment_rows'] if r['phase'] == 'verify' and r['round'] in full]
        assert len(segments) == 4 * len(phases)
        report['modes'][mode] = dict(
            full_k4_rounds=len(phases),
            full_verify_call_mean_ms=statistics.mean(r['elapsed_ms'] for r in phases),
            full_verify_cpu_expert_mean_ms=statistics.mean(r['cpu_busy_ms'] for r in phases),
            full_verify_cpu_result_sync_mean_ms=statistics.mean(r['cpu_result_sync_busy_ms'] for r in phases),
            full_verify_gpu_kernel_mean_ms=statistics.mean(r['gpu_busy_ms'] for r in phases),
            full_verify_h2d_dma_mean_ms=statistics.mean(r['h2d_busy_ms'] for r in phases),
            full_verify_d2h_dma_mean_ms=statistics.mean(r['d2h_busy_ms'] for r in phases),
            sum_segment_envelopes_mean_ms=sum(r['elapsed_ms'] for r in segments) / len(phases),
            sum_segment_no_gpu_kernel_mean_ms=sum(r['gpu_idle_ms'] for r in segments) / len(phases),
            cpu_routes_per_full_verify=sum(r['cpu_routes'] for r in segments) / len(phases),
            all_rounds=len(acceptance[mode]),
            all_drafted_tokens=sum(r['draft_count'] for r in acceptance[mode]),
            all_accepted_draft_tokens=sum(r['accepted_draft_tokens'] for r in acceptance[mode]),
            all_draft_cpu_expert_ms=data['draft']['cpu_busy_ms'],
        )
        with sqlite3.connect(f'file:{folder / mode}.sqlite?mode=ro', uri=True) as db:
            db.row_factory = sqlite3.Row
            diagnostics[mode] = [dict(r) for r in db.execute('SELECT * FROM DIAGNOSTIC_EVENT')]
    report['on_reduction_percent'] = {
        k: 100 * (1 - report['modes']['on'][k] / report['modes']['off'][k])
        for k in ('full_verify_call_mean_ms', 'full_verify_cpu_expert_mean_ms',
                  'full_verify_cpu_result_sync_mean_ms', 'sum_segment_no_gpu_kernel_mean_ms',
                  'cpu_routes_per_full_verify')}
    batches = list(csv.DictReader((folder / 'prefetch_batches.csv').open()))
    report['submitted_experts_by_source'] = dict(Counter({
        source: sum(int(b['submitted']) for b in batches if b['source'] == source)
        for source in {b['source'] for b in batches}}))
    (folder / 'comparison.json').write_text(json.dumps(report, indent=2) + '\n')
    (folder / 'nsys_diagnostics_all.json').write_text(json.dumps(diagnostics, indent=2) + '\n')
    plot_acceptance(HERE / 'plots', acceptance)
    plot_segments(HERE / 'plots', {m: {'summary': s} for m, s in summary.items()})
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
