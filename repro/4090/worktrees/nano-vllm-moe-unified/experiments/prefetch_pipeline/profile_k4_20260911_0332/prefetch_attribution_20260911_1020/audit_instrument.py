"""Process-local prefetch attribution; no added CUDA operations or synchronization.

Diagnostic overhead can affect asynchronous scheduling/adaptive host budgets.
Every wrapper invokes the original function once; no candidate selection replay.
"""
from collections import Counter
from contextlib import contextmanager
import itertools
import threading

import torch


class PrefetchAudit:
    def __init__(self, runner):
        self.runner = runner
        self.runtime = runner.prefetch_runtime
        self.enabled = False
        self.records = []
        self.counter = itertools.count()
        self.local = threading.local()
        self.handles = {}
        self.steps = {}
        self.context = dict(round=-1, draft=0, phase='prefill')
        if self.runtime is not None:
            self.install()

    @contextmanager
    def event(self, kind, **fields):
        row = dict(id=next(self.counter), kind=kind, **fields)
        self.records.append(row)
        with torch.cuda.nvtx.range(f'audit:{kind}:{row["id"]}'):
            yield row

    def wrap(self, obj, name, callback):
        original = getattr(obj, name)
        def wrapped(*args, **kwargs):
            if not self.enabled:
                return original(*args, **kwargs)
            return callback(original, *args, **kwargs)
        setattr(obj, name, wrapped)

    def install(self):
        rt, runner = self.runtime, self.runner

        def begin(original, step_id):
            self.steps[int(step_id)] = dict(self.context)
            return original(step_id)
        self.wrap(rt, 'begin_draft_iteration', begin)

        def offload(original, *args, **kwargs):
            with self.event('metadata_offload', **self.context,
                            layer_start=kwargs.get('layer_start_idx', 0),
                            layer_end=kwargs.get('layer_end_idx')) as row:
                handle = original(*args, **kwargs)
                row['has_handle'] = handle is not None
                if handle is not None:
                    row.update(step=int(handle.step_id), mode=handle.mode,
                               bytes=int(handle.buffer_bytes))
                    self.handles[id(handle)] = row
                return handle
        self.wrap(runner.runtime_meta_recorder, 'offload_async', offload)

        def process(original, item, **kwargs):
            source = self.handles.get(id(item['handle']), {})
            old = getattr(self.local, 'metadata', None)
            with self.event('metadata_process', metadata_id=source.get('id'),
                            step=int(item['step_id']), mode=item['mode'],
                            frontier=item.get('frontier_layer_idx'),
                            processing_origin=kwargs['processing_origin'], block=kwargs['block'],
                            **self.steps.get(int(item['step_id']), {})) as row:
                self.local.metadata = row['id']
                before = runner._profile.get('run_draft_submit_after_stale_skip_count', 0)
                try:
                    row['processed'] = original(item, **kwargs)
                    row['stale_submit'] = runner._profile.get('run_draft_submit_after_stale_skip_count', 0)-before
                    return row['processed']
                finally:
                    self.local.metadata = old
        self.wrap(runner, '_process_prefetch_metadata_item', process)

        def observe(original, runtime_meta, step_id):
            with self.event('observe_draft', step=int(step_id),
                            metadata_process_id=getattr(self.local, 'metadata', None),
                            valid_step=int(step_id) in rt._valid_draft_iteration_steps,
                            layers=list(runtime_meta or {})) as row:
                before = {str(k): len(v) for k, v in rt.draft_segment_index.entries_by_segment.items()}
                result = original(runtime_meta, step_id)
                row.update(entries_before=before, entries_after={str(k): len(v) for k, v in rt.draft_segment_index.entries_by_segment.items()})
                return result
        self.wrap(rt, 'observe_draft', observe)

        def update(original, *args, **kwargs):
            result = original(*args, **kwargs)
            mid = getattr(self.local, 'metadata', None)
            self.records.append(dict(id=next(self.counter), kind='index_update',
                                     metadata_process_id=mid, stats=dict(result)))
            return result
        self.wrap(rt.draft_segment_index, 'update_from_runtime_meta', update)

        for index_name in ('draft_segment_index', 'long_term_segment_index'):
            index = getattr(rt, index_name)
            def candidates(original, _index=index, _name=index_name, **kwargs):
                # Snapshot CPU dictionaries under the caller's existing runtime lock.
                counts = Counter()
                entries = _index.entries_by_segment.get(kwargs['segment_id'], {})
                ttl = int(rt.config.prefetch_history_ttl_steps)
                for key, entry in entries.items():
                    cache = kwargs['layer_caches'].get(key[0])
                    reason = ('missing_cache' if cache is None else
                              'expired' if kwargs['step_id']-entry.last_seen_step > ttl else
                              'inflight' if key in kwargs['inflight_keys'] else
                              'cached' if cache.is_cached_cpu(key[1]) else
                              'pending' if cache.is_pending_cpu(key[1]) else 'eligible')
                    counts[reason] += 1
                result = original(**kwargs)
                assert len(result) == counts['eligible']
                batch = getattr(self.local, 'batch', None)
                if batch is not None:
                    batch['indexes'].append(dict(index=_name, entries=len(entries),
                                                 filter_counts=dict(counts), returned=len(result)))
                return result
            self.wrap(index, 'candidates', candidates)

        for method, source in [('submit_draft_segment_indexed_prefetch', 'draft_boundary'),
                               ('submit_verify_segment_prefetch', 'verify_boundary'),
                               ('submit_phase1_prefetch', 'phase1')]:
            def batch(original, _source=source, **kwargs):
                step = int(kwargs['step_id'])
                target = (rt._draft_segment_indexed_target_segment_id(kwargs.get('frontier_layer_idx'))
                          if _source == 'draft_boundary' else
                          rt._segment_id_for_layer(kwargs['target_layer_start']) if _source == 'verify_boundary' else
                          max(rt._segment_id_for_layer(k) for k in rt.layer_caches))
                ctx = self.steps.get(step, dict(self.context))
                old = getattr(self.local, 'batch', None)
                with self.event('batch', source=_source, step=step, target_segment=target,
                                frontier=kwargs.get('frontier_layer_idx'), **ctx,
                                metadata_process_id=getattr(self.local, 'metadata', None),
                                inflight_before=len(rt.inflight), adaptive_budget=rt._draft_segment_indexed_budget,
                                indexes=[], transfers=[], estimated_expert_ms=[], victim_failures=0) as row:
                    before = dict(rt._profile)
                    self.local.batch = row
                    try:
                        row['submitted'] = original(**kwargs)
                        row['profile_delta'] = {k:v-before.get(k, 0) for k,v in rt._profile.items()
                                                if v != before.get(k, 0)}
                        assert row['submitted'] == len(row['transfers'])
                        if row['submitted']:
                            reason = 'submitted'
                        elif int(rt.config.prefetch_step_budget) <= 0:
                            reason = 'step_budget_zero'
                        elif row['inflight_before'] >= int(rt.config.prefetch_max_inflight):
                            reason = 'inflight_full'
                        elif _source == 'draft_boundary' and row['adaptive_budget'] <= 0:
                            reason = 'adaptive_budget_zero'
                        elif row['indexes'] and not sum(x['returned'] for x in row['indexes']):
                            reason = 'no_eligible_candidates'
                        elif row['profile_delta'].get('draft_segment_indexed_prefetch_skipped_by_budget_count', 0):
                            reason = 'transfer_budget'
                        elif row['victim_failures']:
                            reason = 'no_victim_slot'
                        else:
                            reason = 'other_zero_see_details'
                        row['outcome'] = reason
                        return row['submitted']
                    finally:
                        self.local.batch = old
            self.wrap(rt, method, batch)

        def estimate(original, weights):
            result = original(weights)
            row = getattr(self.local, 'batch', None)
            if row is not None:
                row['estimated_expert_ms'].append(result)
            return result
        self.wrap(rt, '_estimated_expert_transfer_ms', estimate)

        def victim(original, *args, **kwargs):
            result = original(*args, **kwargs)
            row = getattr(self.local, 'batch', None)
            if row is not None and result is None:
                row['victim_failures'] += 1
            return result
        self.wrap(rt, '_select_publish_slot_cpu', victim)

        def transfer(original, **kwargs):
            reservation = kwargs['reservation']
            batch = getattr(self.local, 'batch', None)
            with self.event('transfer', batch_id=batch['id'] if batch else None,
                            source=kwargs['source'], layer=int(reservation.layer_idx),
                            expert=int(reservation.expert_idx)) as row:
                if batch is not None:
                    batch['transfers'].append(row['id'])
                result = original(**kwargs)
                row.update(bytes=result[3], stream_index=result[4])
                return result
        self.wrap(rt, '_begin_prefetch_transfer', transfer)
