"""Process-local annotations for cyclic incremental snapshots and packed DMA.

No added CUDA operations/synchronization. Streaming candidates stay lazy.
Probe overhead is limited to the separate Nsight request, never latency ABBA.
"""
from collections import Counter
from contextlib import contextmanager
import itertools
import threading
import torch


class PrefetchAudit:
    def __init__(self,runner):
        self.runner=runner;self.runtime=runner.prefetch_runtime
        self.enabled=False;self.records=[];self.counter=itertools.count()
        self.local=threading.local();self.handles={};self.steps={}
        self.context=dict(round=-1,draft=0,phase='prefill')
        if self.runtime is not None:self.install()

    @contextmanager
    def event(self,kind,**fields):
        row=dict(id=next(self.counter),kind=kind,**fields);self.records.append(row)
        with torch.cuda.nvtx.range(f'audit:{kind}:{row["id"]}'):
            yield row

    def wrap(self,obj,name,callback):
        original=getattr(obj,name)
        def wrapped(*args,**kwargs):
            if not self.enabled:return original(*args,**kwargs)
            return callback(original,*args,**kwargs)
        setattr(obj,name,wrapped)

    def install(self):
        rt,runner=self.runtime,self.runner
        def begin(original,step_id):
            self.steps[int(step_id)]=dict(self.context)
            return original(step_id)
        self.wrap(rt,'begin_draft_iteration',begin)

        def offload(original,*args,**kwargs):
            with self.event('metadata_offload',**self.context,
                layer_start=kwargs.get('layer_start_idx',0),layer_end=kwargs.get('layer_end_idx')) as row:
                handle=original(*args,**kwargs);row['has_handle']=handle is not None
                if handle is not None:
                    row.update(step=int(handle.step_id),mode=handle.mode,bytes=int(handle.buffer_bytes))
                    self.handles[id(handle)]=row
                return handle
        self.wrap(runner.runtime_meta_recorder,'offload_async',offload)

        def process(original,item,**kwargs):
            source=self.handles.get(id(item['handle']),{})
            old=getattr(self.local,'metadata',None)
            with self.event('metadata_process',metadata_id=source.get('id'),step=int(item['step_id']),
                mode=item['mode'],frontier=item.get('frontier_layer_idx'),
                processing_origin=kwargs['processing_origin'],block=kwargs['block'],
                **{k:source[k] for k in ('round','draft','phase') if k in source}) as row:
                self.local.metadata=row['id']
                try:
                    row['processed']=original(item,**kwargs)
                    return row['processed']
                finally:self.local.metadata=old
        self.wrap(runner,'_process_prefetch_metadata_item',process)

        for obj,name in [(runner.runtime_meta_recorder,'collect'),
                         (runner,'_publish_prefetch_candidate_view'),
                         (rt,'capture_candidate_snapshot'),(rt,'install_candidate_snapshot'),
                         (rt,'publish_direct_active_ready'),(rt,'drain_direct_active_ready')]:
            def host(original,*args,_name=name,**kwargs):
                with self.event('host_'+_name,metadata_process_id=getattr(self.local,'metadata',None)):
                    return original(*args,**kwargs)
            self.wrap(obj,name,host)

        for method,source in [('submit_draft_segment_indexed_prefetch','draft_boundary'),
                              ('submit_verify_segment_prefetch','verify_boundary')]:
            def batch(original,_source=source,**kwargs):
                step=int(kwargs['step_id'])
                target=(rt._draft_segment_indexed_target_segment_id(kwargs['frontier_layer_idx'])
                        if _source=='draft_boundary' else rt._segment_id_for_layer(kwargs['target_layer_start']))
                ctx=self.steps.get(step,dict(self.context))
                old=getattr(self.local,'batch',None)
                with self.event('batch',source=_source,step=step,target_segment=target,
                    frontier=kwargs.get('frontier_layer_idx'),**ctx,
                    metadata_process_id=getattr(self.local,'metadata',None),
                    inflight_before=len(rt.inflight),adaptive_budget=rt._draft_segment_indexed_budget,
                    indexes=[],transfers=[],candidates_yielded=[],iterator_exhausted=False) as row:
                    self.local.batch=row;before=dict(rt._profile)
                    try:
                        row['submitted']=original(**kwargs)
                        if _source=='verify_boundary' and getattr(rt.config,'predictive_adaptive_verify_budget',False):
                            row['source_budget']=dict(rt._verify_budget_state(rt._segment_cost_context).__dict__)
                            row['predicted_source_ms']=rt._segment_cost_ms.get(rt._segment_cost_context)
                        row['indexes']=[dict(index='stream_yielded',entries=len(row['candidates_yielded']),returned=len(row['candidates_yielded']))]
                        row['profile_delta']={k:v-before.get(k,0) for k,v in rt._profile.items() if v!=before.get(k,0)}
                        assert row['submitted']==len(row['transfers'])
                        row['outcome']=('submitted' if row['submitted'] else
                            'inflight_full' if row['inflight_before']>=rt.config.prefetch_max_inflight else
                            'adaptive_budget_zero' if _source=='draft_boundary' and row['adaptive_budget']<=0 else
                            'no_positive_eligible_candidate' if row['iterator_exhausted'] and not row['candidates_yielded'] else
                            'zero_see_counters')
                        return row['submitted']
                    finally:self.local.batch=old
            self.wrap(rt,method,batch)

        def candidates(original,**kwargs):
            batch=getattr(self.local,'batch',None)
            if batch is not None:
                sources=Counter();versions={}
                for layer in range(kwargs['layer_start'],kwargs['layer_end']):
                    source=('draft' if layer in rt._published_candidate_versions['draft'] else
                            'verify' if layer in rt._published_candidate_versions['verify'] else 'prefill')
                    sources[source]+=1;versions[str(layer)]=dict(source=source,
                        version=rt._published_candidate_versions[source].get(layer))
                batch['source_layers']=dict(sources);batch['candidate_versions']=versions
            iterator=original(**kwargs)
            def observed():
                for candidate in iterator:
                    if batch is not None:
                        batch['candidates_yielded'].append(dict(layer=int(candidate.layer_idx),expert=int(candidate.expert_idx),
                            source=candidate.source,priority=float(candidate.priority)))
                    yield candidate
                if batch is not None:batch['iterator_exhausted']=True
            return observed()
        self.wrap(rt,'_iter_cyclic_segment_candidates',candidates)

        def transfer(original,**kwargs):
            reservation=kwargs['reservation'];batch=getattr(self.local,'batch',None)
            with self.event('transfer',batch_id=batch['id'] if batch else None,source=kwargs['source'],
                layer=int(reservation.layer_idx),expert=int(reservation.expert_idx),
                slot=int(reservation.active_slot_idx),generation=int(reservation.generation)) as row:
                if batch is not None:batch['transfers'].append(row['id'])
                result=original(**kwargs);row.update(bytes=result[3],stream_index=result[4]);return result
        self.wrap(rt,'_begin_prefetch_transfer',transfer)

        for layer,cache in runner.layer_caches.items():
            def commit(original,reservation,_layer=int(layer),**kwargs):
                with self.event('weight_commit',layer=_layer,expert=int(reservation.expert_idx),
                    slot=int(reservation.active_slot_idx),generation=int(reservation.generation)) as row:
                    row['committed']=original(reservation,**kwargs);return row['committed']
            self.wrap(cache,'_commit_deferred_weights',commit)
