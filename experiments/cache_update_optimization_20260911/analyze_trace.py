"""Report observed CUDA overlap and host API latency; do not infer idle causes."""
import argparse
from bisect import bisect_right
from collections import defaultdict
import json
from pathlib import Path
import sqlite3
import statistics


def merged(intervals):
    result = []
    for start, end in sorted(intervals):
        if end <= start:
            continue
        if result and start <= result[-1][1]:
            result[-1][1] = max(end, result[-1][1])
        else:
            result.append([start, end])
    return result


def duration(intervals):
    return sum(end-start for start, end in merged(intervals))


def intersection(left, right):
    left, right = merged(left), merged(right)
    i = j = 0
    overlap = []
    while i < len(left) and j < len(right):
        lo, hi = max(left[i][0], right[j][0]), min(left[i][1], right[j][1])
        if hi > lo:
            overlap.append([lo, hi])
        if left[i][1] < right[j][1]:
            i += 1
        else:
            j += 1
    return overlap


def distribution(values):
    if not values:
        return dict(count=0)
    ordered = sorted(values)
    return dict(count=len(values), mean_us=statistics.mean(values)/1e3,
                p50_us=statistics.median(values)/1e3,
                p95_us=ordered[min(len(values)-1, int(len(values)*.95))]/1e3,
                max_us=max(values)/1e3, sum_ms=sum(values)/1e6)


def analyze(path):
    db = sqlite3.connect(f'file:{path.resolve()}?mode=ro', uri=True)
    db.row_factory = sqlite3.Row
    names = dict(db.execute('select id,value from StringIds'))
    kinds = {r['id']: r['label'] for r in db.execute('select * from ENUM_CUDA_MEMCPY_OPER')}
    nvtx = list(db.execute('select start,end,text,textId,globalTid from NVTX_EVENTS where end is not null'))
    labels = defaultdict(list)
    labeled_threads = defaultdict(lambda: defaultdict(list))
    for row in nvtx:
        label = row['text'] or names.get(row['textId'], '')
        if label.startswith('cache_audit:'):
            label = label.removeprefix('cache_audit:')
            labels[label].append([row['start'], row['end']])
            labeled_threads[label][row['globalTid']].append([row['start'], row['end']])
    labeled_threads = {label: {tid: sorted(ranges) for tid, ranges in threads.items()}
                       for label, threads in labeled_threads.items()}

    def inside(label, api):
        ranges = labeled_threads.get(label, {}).get(api['globalTid'], [])
        index = bisect_right(ranges, [api['start'], float('inf')])-1
        return index >= 0 and api['start'] < ranges[index][1]
    phases = labels['run_draft'] + labels['run_verify']
    if not phases:
        raise ValueError('No annotated decode phases in trace')
    lo, hi = min(a for a, b in phases), max(b for a, b in phases)
    copies = [dict(r) for r in db.execute('select * from CUPTI_ACTIVITY_KIND_MEMCPY')
              if r['end'] > lo and r['start'] < hi]
    kernels = [dict(r) for r in db.execute('select * from CUPTI_ACTIVITY_KIND_KERNEL')
               if r['end'] > lo and r['start'] < hi]
    runtimes = list(db.execute('select * from CUPTI_ACTIVITY_KIND_RUNTIME'))
    # One process; retain only unambiguous correlation IDs.
    runtime_groups = defaultdict(list)
    for r in runtimes:
        runtime_groups[r['correlationId']].append(r)
    runtime_by_id = {cid: rows[0] for cid, rows in runtime_groups.items() if len(rows) == 1}
    clip = lambda rows: [[max(lo, r['start']), min(hi, r['end'])] for r in rows]
    paired = [r for r in kernels if '_copy_expert_pair' in names.get(r['shortName'], '')]
    other = [r for r in kernels if '_copy_expert_pair' not in names.get(r['shortName'], '')]
    h2d = [r for r in copies if r['copyKind'] == 1 and r['bytes'] in (3*2**20, 6*2**20, 9*2**20)]
    d2d = [r for r in copies if r['copyKind'] == 8 and r['bytes'] in (3*2**20, 6*2**20)]
    h2d_intervals = clip(h2d)
    busy = duration(h2d_intervals)
    overlap = duration(intersection(h2d_intervals, clip(other)))
    copy_stats = {}
    for kind in sorted({r['copyKind'] for r in copies}):
        rows = [r for r in copies if r['copyKind'] == kind]
        # Graph-node copies correlate to the parent cudaGraphLaunch. Counting
        # that launch once per node grossly inflates "memcpy API" latency.
        api = {r['correlationId']: runtime_by_id[r['correlationId']] for r in rows
               if r['correlationId'] in runtime_by_id
               and names[runtime_by_id[r['correlationId']]['nameId']].startswith('cudaMemcpy')}
        copy_stats[kinds.get(kind, str(kind))] = dict(count=len(rows), bytes=sum(r['bytes'] for r in rows),
            gpu_busy_ms=duration(clip(rows))/1e6,
            explicit_memcpy_host_api=distribution([r['end']-r['start'] for r in api.values()]))
    metadata = []
    queue_delays = []
    for row in copies:
        api = runtime_by_id.get(row['correlationId'])
        if row['copyKind'] == 2 and api is not None and names[api['nameId']].startswith('cudaMemcpy') and inside('offload_async', api):
            metadata.append(row)
            queue_delays.append(max(0, row['start']-api['end']))
    kernel_stats = defaultdict(list)
    for row in kernels:
        kernel_stats[names.get(row['shortName'], str(row['shortName']))].append(row['end']-row['start'])
    return dict(sqlite=str(path), decode_host_envelope_ms=(hi-lo)/1e6,
        host_ranges_capture={k: distribution([b-a for a,b in ranges]) for k, ranges in labels.items()},
        host_ranges_decode={k: distribution([min(hi,b)-max(lo,a) for a,b in ranges if b > lo and a < hi])
                            for k, ranges in labels.items()},
        copies=copy_stats, expert_h2d_count=len(h2d), expert_h2d_bytes=sum(r['bytes'] for r in h2d),
        expert_h2d_by_size={str(size): sum(r['bytes'] == size for r in h2d)
                            for size in sorted({r['bytes'] for r in h2d})},
        fused_histogram_kernel=distribution([r['end']-r['start'] for r in kernels
                                             if '_record_histogram' in names.get(r['shortName'], '')]),
        metadata_d2h_count=len(metadata), metadata_d2h_bytes=sum(r['bytes'] for r in metadata),
        metadata_d2h_busy_ms=duration(clip(metadata))/1e6,
        metadata_submit_return_to_dma_start=distribution(queue_delays),
        expert_h2d_busy_ms=busy/1e6, expert_h2d_overlap_other_kernel_ms=overlap/1e6,
        expert_h2d_overlap_fraction=overlap/busy if busy else None,
        expert_d2d_dma_count=len(d2d), expert_d2d_dma_busy_ms=duration(clip(d2d))/1e6,
        paired_copy_kernel=distribution([r['end']-r['start'] for r in paired]),
        kernels={k: distribution(v) for k,v in sorted(kernel_stats.items(), key=lambda item: -sum(item[1]))[:15]},
        caution='Separate CUPTI/NVTX diagnostic, not TPOT. GPU intervals are clipped to the first host draft through last host verify envelope; delayed work outside it is excluded. Expert transfers are identified by Qwen split 6/3 or packed 9 MiB size, not by useful consumption. Other kernels include bookkeeping but exclude the paired D2D copy kernel. Overlap is interval union, not proof that all transfers meet their use deadline. Idle gaps alone do not establish blocking causes. Host timings overlap and are not additive.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('sqlite', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = analyze(args.sqlite)
    args.output.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps({k: v for k,v in result.items() if not k.startswith('host_ranges') and k != 'kernels'}, indent=2))


if __name__ == '__main__':
    main()
