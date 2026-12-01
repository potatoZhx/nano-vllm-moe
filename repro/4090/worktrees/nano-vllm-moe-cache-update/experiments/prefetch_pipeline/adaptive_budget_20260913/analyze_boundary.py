"""Validate real DMA release against prior/current source GPU segments."""
import collections
import csv
import json
from pathlib import Path
import statistics

from analyze import extract
from analyze_results import attribute

HERE = Path(__file__).resolve().parent


def main():
    folder = HERE / 'profile'
    data = extract(folder, 'on')
    attribution = attribute(folder)
    origin = data['origin']
    segments = data['segments']
    by_key = {(s['round'], s['phase'], s['draft'], s['segment']): s for s in segments}
    ordered = sorted(segments, key=lambda s: s['start'])
    previous_by_key = {(s['round'], s['phase'], s['draft'], s['segment']): ordered[i - 1]
                       for i, s in enumerate(ordered) if i}
    copies = list(csv.DictReader((folder / 'prefetch_dma.csv').open()))
    groups = collections.defaultdict(list)
    for c in copies:
        groups[int(c['batch_id'])].append(c)
    batches = list(csv.DictReader((folder / 'prefetch_batches.csv').open()))
    violations, rows, checked_copies = [], [], 0
    for batch in batches:
        phase = 'draft' if batch['source'] == 'draft_boundary' else 'verify'
        seg_id = int(batch['source_segment'])
        key = (int(batch['round']), phase, int(batch['draft']), seg_id)
        source = by_key[key]
        # Include S0 across draft calls / phase transitions, not only S1-S3.
        previous = previous_by_key.get(key)
        cs = groups[int(batch['batch_id'])]
        for c in cs:
            start = float(c['dma_start_ms'])
            checked_copies += previous is not None
            if previous and start < (previous['end'] - origin) / 1e6 - .001:
                violations.append(dict(batch=batch['batch_id'], transfer=c['transfer_id'],
                                       source_segment=seg_id, dma_start_ms=start,
                                       previous_end_ms=(previous['end'] - origin) / 1e6))
        rows.append(dict(phase=phase, round=int(batch['round']), draft=int(batch['draft']),
                         source_segment=seg_id, submitted=int(batch['submitted']),
                         graph_ms=(source['end'] - source['start']) / 1e6,
                         first_dma_ms=min((float(c['dma_start_ms']) for c in cs), default=None),
                         last_dma_ms=max((float(c['dma_end_ms']) for c in cs), default=None),
                         graph_start_ms=(source['start'] - origin) / 1e6,
                         graph_end_ms=(source['end'] - origin) / 1e6,
                         dma_busy_ms=sum(float(c['dma_duration_ms']) for c in cs)))
    assert not violations, violations[:10]
    summary = dict(attribution=attribution, premature_h2d_violations=violations,
                   copies_checked_against_preceding_gpu_segment=checked_copies,
                   verify=[dict(segment=i,
                     mean_submitted=statistics.mean(r['submitted'] for r in rows
                       if r['phase'] == 'verify' and r['source_segment'] == i),
                     mean_dma_busy_ms=statistics.mean(r['dma_busy_ms'] for r in rows
                       if r['phase'] == 'verify' and r['source_segment'] == i)) for i in range(4)],
                   batches=rows)
    (folder / 'boundary_validation.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps({k: v for k, v in summary.items() if k != 'batches'}, indent=2))


if __name__ == '__main__':
    main()
