"""Opt-in, experiment-local CUDA event spans; no engine policy changes."""
import functools
import inspect
import threading
from time import perf_counter


class Collector:
    def __init__(self):
        import torch
        self.torch = torch
        self.events = []
        self.originals = []
        self.lock = threading.Condition()
        self.inflight = 0
        self.round_id = -1
        self.active = False

    def install(self):
        from nanovllm.engine.speculative.spec_engine import SpeculativeEngine
        from nanovllm.engine.model_runner import ModelRunner
        from nanovllm.expert.cache import LayerExpertCache
        self.wrap(SpeculativeEngine, 'speculative_step', 'round', 'round')
        self.wrap(ModelRunner, 'run_draft', 'compute', 'draft')
        self.wrap(ModelRunner, 'run_verify', 'compute', 'verify')
        from nanovllm.engine.prefetch_wiring import PrefetchWiringMixin
        from nanovllm.layers.fuse_moe.kt_direct_backend import KtDirectCpuMoeBackend
        self.wrap_host(PrefetchWiringMixin, '_process_prefetch_metadata_item')
        self.wrap_host(ModelRunner, 'wait_prefetch_for_verify')
        self.wrap_host(KtDirectCpuMoeBackend, 'forward')
        for name in ('begin_async_put_to_active', 'begin_async_put_to_staging'):
            self.wrap(LayerExpertCache, name, 'h2d', 'expert_transfer')

    def wrap_host(self, cls, name):
        original = getattr(cls, name)
        collector = self

        @functools.wraps(original)
        def wrapped(obj, *args, **kwargs):
            with collector.lock:
                recording = collector.active
                if recording:
                    collector.inflight += 1
            if not recording:
                return original(obj, *args, **kwargs)
            start = perf_counter()
            round_id = collector.round_id
            try:
                return original(obj, *args, **kwargs)
            finally:
                end = perf_counter()
                with collector.lock:
                    collector.events.append(dict(lane='cpu', kind='cpu_work',
                        round_id=round_id, stream_id=threading.get_ident(),
                        host_start=start, host_end=end, operation=name,
                        timing_kind='host call interval'))
                    collector.inflight -= 1
                    collector.lock.notify_all()
        self.originals.append((cls, name, original))
        setattr(cls, name, wrapped)

    def wrap(self, cls, name, lane, kind):
        original = getattr(cls, name)
        signature = inspect.signature(original)
        collector = self

        @functools.wraps(original)
        def wrapped(obj, *args, **kwargs):
            with collector.lock:
                recording = collector.active
                if recording:
                    collector.inflight += 1
            if not recording:
                return original(obj, *args, **kwargs)
            torch = collector.torch
            fields = {}
            if kind == 'round':
                collector.round_id += 1
            if lane == 'h2d':
                bound = signature.bind(obj, *args, **kwargs)
                stream = bound.arguments.get('stream')
                stream = stream if stream is not None else torch.cuda.current_stream()
                reservation = bound.arguments['reservation']
                fields = {k: int(getattr(reservation, k)) for k in ('layer_idx', 'expert_idx')}
            else:
                stream = torch.cuda.current_stream()
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            event = dict(lane=lane, kind=kind, round_id=collector.round_id,
                         start=start, end=end, stream_id=int(stream.cuda_stream), **fields)
            start.record(stream)
            try:
                return original(obj, *args, **kwargs)
            finally:
                end.record(stream)
                with collector.lock:
                    collector.events.append(event)
                    collector.inflight -= 1
                    collector.lock.notify_all()
        self.originals.append((cls, name, original))
        setattr(cls, name, wrapped)

    def start(self):
        self.torch.cuda.synchronize()
        self.origin = self.torch.cuda.Event(enable_timing=True)
        self.origin.record()
        self.origin.synchronize()
        self.host_origin = perf_counter()  # Approximate host/GPU alignment after one boundary sync.
        self.active = True

    def finish(self, round_index):
        with self.lock:
            self.active = False
            self.lock.wait_for(lambda: self.inflight == 0)
        # Called after the request has completed. No per-layer/round synchronization.
        self.torch.cuda.synchronize()
        rows = []
        for event in self.events:
            row = {k: v for k, v in event.items() if k not in ('start', 'end', 'host_start', 'host_end')}
            if 'host_start' in event:
                row['start_ms'] = (event['host_start']-self.host_origin)*1000
                row['end_ms'] = (event['host_end']-self.host_origin)*1000
            else:
                row['start_ms'] = self.origin.elapsed_time(event['start'])
                row['end_ms'] = self.origin.elapsed_time(event['end'])
            rows.append(row)
        rounds = sorted((r for r in rows if r['kind'] == 'round'), key=lambda r: r['round_id'])
        if not 0 <= round_index < len(rounds):
            raise ValueError(f'round-index {round_index} unavailable: collected {len(rounds)} rounds; increase --output-tokens')
        chosen = rounds[round_index]
        lo, hi = chosen['start_ms'], chosen['end_ms']
        selected = []
        for row in rows:
            if row['lane'] == 'round' or row['end_ms'] <= lo or row['start_ms'] >= hi:
                continue
            # Transfer attribution uses temporal overlap, including previous-round work.
            if row['lane'] == 'compute' and row['round_id'] != chosen['round_id']:
                continue
            selected.append(dict(row, start_ms=max(lo, row['start_ms'])-lo,
                                 end_ms=min(hi, row['end_ms'])-lo,
                                 clipped=row['start_ms'] < lo or row['end_ms'] > hi))
        return dict(round_index=round_index, duration_ms=hi-lo,
                    events=sorted(selected, key=lambda r: (r['lane'], r['start_ms'])),
                    collected_rounds=len(rounds), raw_events=rows)

    def restore(self):
        self.active = False
        for cls, name, original in reversed(self.originals):
            setattr(cls, name, original)
