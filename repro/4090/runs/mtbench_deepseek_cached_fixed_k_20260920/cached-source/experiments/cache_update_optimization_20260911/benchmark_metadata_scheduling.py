"""CPU-only scheduling probe; simulated wakeups are not engine latency."""
from collections import defaultdict
import json
from pathlib import Path
import statistics
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT/'tests')]
import torch
from nanovllm.expert.runtime_meta import LayerRuntimeMetaCPU
from test_metadata_stats import runner


def main():
    output = Path(sys.argv[1])
    gen = torch.Generator().manual_seed(20260912)
    metadata = {}
    for layer in range(12):
        counts = torch.bincount(torch.randint(0, 128, (35*8,), generator=gen), minlength=128)
        ids = torch.nonzero(counts).flatten()
        metadata[layer] = LayerRuntimeMetaCPU(1, 'verify_kt_hybrid', layer, 35,
            aggregated_expert_ids=ids, aggregated_activation_count=counts[ids],
            expert_status=torch.randint(0, 3, (128,), generator=gen, dtype=torch.int8),
            execution_activation_count=counts+1)
    default_interval = sys.getswitchinterval()
    modes = [('torch', False, default_interval), ('numpy', False, default_interval),
             ('numpy', True, default_interval), ('numpy', False, .001)]
    results = []
    for repeat in range(4):
        for backend, do_yield, interval in modes if repeat % 2 == 0 else modes[::-1]:
            obj = runner(backend)
            stop = threading.Event()
            iterations = [0]
            def worker():
                while not stop.is_set():
                    obj._record_verify_metadata_profile_from_runtime_meta(metadata, mode='verify_kt_hybrid', step_id=1)
                    iterations[0] += 1
                    if do_yield:
                        time.sleep(0)
            sys.setswitchinterval(interval)
            thread = threading.Thread(target=worker)
            startup = time.perf_counter()
            thread.start()
            start = time.perf_counter()
            startup_ms = (start-startup)*1e3
            lateness = []
            while time.perf_counter()-start < 1.5:
                requested = time.perf_counter()+.001
                time.sleep(.001)
                lateness.append(max(0., time.perf_counter()-requested)*1e3)
            stop.set()
            thread.join()
            elapsed = time.perf_counter()-startup
            sys.setswitchinterval(default_interval)
            lateness.sort()
            results.append(dict(repeat=repeat, backend=backend, yield_between_segments=do_yield,
                switch_interval_ms=interval*1e3, segment_updates_per_second=iterations[0]/elapsed,
                thread_start_return_ms=startup_ms,
                wakeups=len(lateness), mean_wakeup_lateness_ms=statistics.mean(lateness),
                p95_wakeup_lateness_ms=lateness[int(len(lateness)*.95)], max_wakeup_lateness_ms=max(lateness)))
    output.write_text(json.dumps(dict(results=results, caution='Two CPU threads, 12-layer synthetic histogram worker and 1 ms sleeping observer. Measures a scheduling mechanism only; does not prove GIL explains actual engine stalls or establish a TPOT improvement.'), indent=2)+'\n')
    groups = defaultdict(list)
    for row in results:
        groups[(row['backend'], row['yield_between_segments'], row['switch_interval_ms'])].append(row)
    for key, rows in groups.items():
        print(key, {name: statistics.median(row[name] for row in rows)
                    for name in ['segment_updates_per_second', 'p95_wakeup_lateness_ms', 'max_wakeup_lateness_ms']})


if __name__ == '__main__':
    main()
