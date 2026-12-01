"""Benchmark-only host/CUDA interval instrumentation, with nested ownership."""
from __future__ import annotations

import ast
import copy
from contextlib import contextmanager
import inspect
import threading
import time
import textwrap


class Recorder:
    def __init__(self, torch, *, enabled=True, nvtx=False, pool_size=120000):
        self.torch = torch
        self.enabled = enabled
        self.nvtx = nvtx
        self.main_thread = threading.get_ident()
        self.stream = torch.cuda.current_stream()
        self.local = threading.local()
        self.active = False
        self.request = -1
        self.round = -1
        self.entries = []
        self.transfer_events = {}
        self.next_id = 0
        self.pool = []
        self.pool_cursor = 0
        if enabled:
            # Materialize CUDA handles before model measurement. Reuse only
            # after the common request-boundary device drain in both variants.
            self.pool = [torch.cuda.Event(enable_timing=True) for _ in range(pool_size)]
            for event in self.pool:
                event.record(self.stream)
            torch.cuda.synchronize()
        self.anchor = torch.cuda.Event(enable_timing=True)

    def event(self):
        if self.pool_cursor >= len(self.pool):
            raise RuntimeError("CUDA event pool exhausted; measurement is invalid")
        event = self.pool[self.pool_cursor]
        self.pool_cursor += 1
        return event

    def reset(self, request):
        self.request = request
        self.round = -1
        self.active = False
        self.entries = []
        self.transfer_events = {}
        self.pool_cursor = 0
        self.anchor.record(self.stream)

    def begin(self, name, *, gpu=True, stream=None, meta=None):
        if not self.enabled or not self.active:
            return None
        main = threading.get_ident() == self.main_thread
        if not main:
            # Detailed background time is already in runtime counters. Avoid
            # recording main-stream probes from background threads.
            return None
        stack = getattr(self.local, "stack", None)
        if stack is None:
            stack = self.local.stack = []
        stream = self.stream if stream is None else stream
        entry = dict(id=self.next_id, name=name, parent=stack[-1]["id"] if stack else None,
            request=self.request, round=self.round, thread=threading.get_ident(),
            meta=meta or {}, stream=int(stream.cuda_stream) if gpu else None)
        self.next_id += 1
        if self.nvtx:
            self.torch.cuda.nvtx.range_push(f"oh:{entry['id']}:{name}")
        entry["outer_start_ns"] = time.perf_counter_ns()
        if gpu:
            entry["begin_event"], entry["end_event"] = self.event(), self.event()
            entry["begin_event"].record(stream)
        entry["start_ns"] = time.perf_counter_ns()
        stack.append(entry)
        return entry

    def end(self, entry):
        if entry is None:
            return
        entry["end_ns"] = time.perf_counter_ns()
        if "end_event" in entry:
            # All regular spans use the compute stream. Transfer spans pass
            # their stream explicitly and are finalized by end_on_stream.
            entry["end_event"].record(self.stream)
        self._finish(entry)

    def end_on_stream(self, entry, stream):
        if entry is None:
            return
        entry["end_ns"] = time.perf_counter_ns()
        entry["end_event"].record(stream)
        self._finish(entry)

    def _finish(self, entry):
        entry["outer_end_ns"] = time.perf_counter_ns()
        stack = self.local.stack
        assert stack.pop() is entry
        self.entries.append(entry)
        if self.nvtx:
            self.torch.cuda.nvtx.range_pop()

    def wrap(self, original, name, *, gpu=True, predicate=None):
        def measured(*args, **kwargs):
            if predicate is not None and not predicate(*args, **kwargs):
                return original(*args, **kwargs)
            entry = self.begin(name, gpu=gpu)
            try:
                return original(*args, **kwargs)
            finally:
                self.end(entry)
        return measured

    def export(self):
        # Caller has already drained the device outside measured request time.
        rows = []
        for entry in sorted(self.entries, key=lambda e: e["id"]):
            out = {k:v for k,v in entry.items() if not k.endswith("_event")}
            out["host_ms"] = (entry["end_ns"] - entry["start_ns"]) / 1e6
            out["instrumented_host_ms"] = (entry["outer_end_ns"] - entry["outer_start_ns"]) / 1e6
            if "begin_event" in entry:
                out["gpu_start_ms"] = self.anchor.elapsed_time(entry["begin_event"])
                out["gpu_end_ms"] = self.anchor.elapsed_time(entry["end_event"])
                out["gpu_span_ms"] = entry["begin_event"].elapsed_time(entry["end_event"])
                assert out["gpu_span_ms"] >= 0
            rows.append(out)
        return rows


def patch_policy(original, recorder, old_instrument):
    """Use exactly the previously audited policy regions, now with GPU probes."""
    tree = ast.parse(textwrap.dedent(inspect.getsource(original)))
    reference = ast.dump(tree, include_attributes=False)
    fn = tree.body[0]
    loop = next(n for n in fn.body if isinstance(n, ast.For) and isinstance(n.target, ast.Name) and n.target.id == "step_idx")
    spans = []
    wrap = old_instrument.wrap_range
    ass = old_instrument.assignment
    call = old_instrument.call_statement
    wrap(loop.body, "decision", ass("stop"), lambda n:isinstance(n,ast.If) and isinstance(n.test,ast.Name) and n.test.id=="stop",spans)
    wrap(loop.body, "signal_processing", call("_record_tpot_draft_cost"), lambda n:isinstance(n,ast.For) and isinstance(n.target,ast.Tuple),spans)
    wrap(loop.body, "step_prepare",ass("candidate_len"),ass("draft_result"),spans)
    wrap(fn.body,"round_setup",ass("draft_tokens_map"),ass("draft_loop_t0"),spans)
    wrap(fn.body,"cost_feedback",ass("verify_history_cost_prediction_ms"),call("_record_tpot_verify_cost"),spans,include_end=True)
    restored=old_instrument.StripTimers().visit(copy.deepcopy(tree))
    assert ast.dump(restored,include_attributes=False)==reference
    for node in ast.walk(tree):
        if isinstance(node,ast.Assign) and getattr(node,"_overhead_inserted",False):
            name=node.targets[0].id.removeprefix("_overhead_start_")
            node.value=ast.Call(func=ast.Name(id="_overhead_begin",ctx=ast.Load()),args=[ast.Constant(name)],keywords=[])
        if isinstance(node,ast.Try) and getattr(node,"_overhead_wrapper",False):
            c=node.finalbody[0].value
            c.func=ast.Name(id="_overhead_end",ctx=ast.Load())
            c.args=c.args[1:]
    ast.fix_missing_locations(tree)
    namespace=dict(original.__globals__)
    namespace.update(_overhead_begin=recorder.begin,_overhead_end=recorder.end)
    exec(compile(tree,original.__code__.co_filename+":critical_overhead","exec"),namespace)
    return namespace[original.__name__],dict(ast_roundtrip_equal=True,spans=spans),ast.unparse(tree)


class TimedLock:
    def __init__(self, lock, recorder):
        self.lock, self.recorder = lock, recorder

    def acquire(self, blocking=True, timeout=-1):
        # Keep uncontended and recursive acquisition cheap. Record only actual
        # blocking contention, including contention on the metadata worker.
        if self.lock.acquire(False):
            return True
        if not blocking:
            return False
        entry=self.recorder.begin("metadata_lock_wait")
        try:
            return self.lock.acquire(blocking,timeout)
        finally:
            self.recorder.end(entry)

    def release(self):
        return self.lock.release()

    def __enter__(self):
        self.acquire()
        return self

    def __exit__(self,*args):
        self.release()


def install(llm, recorder, old_instrument):
    import types
    import torch
    engine, runner = llm.spec_engine, llm.model_runner
    original=type(engine).speculative_step
    patched,manifest,source=patch_policy(original,recorder,old_instrument)
    def step(self,seqs):
        recorder.active=True
        recorder.round += 1
        try:
            return patched(self,seqs)
        finally:
            recorder.active=False
    engine.speculative_step=types.MethodType(step,engine)
    engine._prepare_model_free_request=recorder.wrap(engine._prepare_model_free_request,"request_state")
    runner._acceptance_extractor.read_outputs=recorder.wrap(runner._acceptance_extractor.read_outputs,"acceptance_readback")
    # Entropy is a separate compiled program in the frozen sampler. Its
    # softmax/log reduction and the estimator input copy are incremental work.
    runner.sampler._entropy_unfiltered=recorder.wrap(runner.sampler._entropy_unfiltered,"entropy_gpu")
    runner._acceptance_extractor.set_entropy_from_sampler=recorder.wrap(
        runner._acceptance_extractor.set_entropy_from_sampler,"estimator_input")
    runner._prefetch_runtime_lock=TimedLock(runner._prefetch_runtime_lock,recorder)
    runtime=runner.prefetch_runtime
    for attr,label in [
        ("submit_draft_segment_indexed_prefetch","draft_submit"),
        ("submit_verify_segment_prefetch","verify_submit"),
        ("publish_direct_active_ready","publication"),
        ("prepare_segment_prefetch","budget_prepare"),
        ("drain_direct_active_ready","host_drain"),
        ("wait_for_verify","verify_entry_wait"),
    ]:
        if hasattr(runtime,attr):
            setattr(runtime,attr,recorder.wrap(getattr(runtime,attr),label))
    for attr,label in [
        ("_enqueue_draft_segment_metadata","metadata_enqueue"),
        ("_enqueue_prefetch_metadata","metadata_enqueue"),
        ("_flush_pending_prefetch_metadata","metadata_flush"),
        ("_wait_for_prefetch_device_reuse","metadata_reuse_wait"),
        ("_wait_for_prefetch_async_drain","metadata_drain_wait"),
        ("_wait_for_verify_boundary_prefetch_drain","metadata_drain_wait"),
    ]:
        if hasattr(runner,attr):
            setattr(runner,attr,recorder.wrap(getattr(runner,attr),label))
    # Capture the mandatory GPU tail of the acceptance estimator separately
    # from the common LM head and sampler work.
    nvtx_stack=threading.local()
    old_push,old_pop=runner._nvtx_push,runner._nvtx_pop
    def push(name):
        stack=getattr(nvtx_stack,"stack",None)
        if stack is None:stack=nvtx_stack.stack=[]
        entry=recorder.begin("acceptance_gpu") if name=="nano:draft_acceptance_tail_graph" else None
        stack.append(entry)
        old_push(name)
    def pop():
        old_pop()
        recorder.end(nvtx_stack.stack.pop())
    runner._nvtx_push,runner._nvtx_pop=push,pop
    old_begin=runtime._begin_prefetch_transfer
    def transfer(**kwargs):
        stream=runtime.transfer_streams[runtime._next_transfer_stream_idx]
        reservation=kwargs["reservation"]
        meta=dict(layer=int(reservation.layer_idx),expert=int(reservation.expert_idx),
            source=kwargs["source"],bytes=runtime._expert_weight_bytes(kwargs["weights"]))
        entry=recorder.begin("transfer_stream_span",stream=stream,meta=meta)
        try:
            result=old_begin(**kwargs)
            # Keep a strong reference so a destroyed event's Python id cannot
            # be reused and mistaken for a prefetch dependency. Prefill events
            # are also labeled, even though their producer time is excluded.
            recorder.transfer_events[id(result[0])]=(result[0],entry["id"] if entry is not None else -1)
            return result
        finally:
            recorder.end_on_stream(entry,stream)
    runtime._begin_prefetch_transfer=transfer
    original_wait=torch.cuda.Stream.wait_event
    def wait_event(stream,event):
        if int(stream.cuda_stream)!=int(recorder.stream.cuda_stream):
            return original_wait(stream,event)
        transfer_record=recorder.transfer_events.get(id(event))
        transfer_id=transfer_record[1] if transfer_record is not None else None
        label="weight_wait" if transfer_id is not None else "other_stream_wait"
        entry=recorder.begin(label,meta=dict(transfer_id=transfer_id))
        try:
            return original_wait(stream,event)
        finally:
            recorder.end(entry)
    torch.cuda.Stream.wait_event=wait_event
    return manifest,source


def validate_probe(recorder):
    """Check visible, hidden and consumer-wait cases using real CUDA queues."""
    torch=recorder.torch
    recorder.reset(-2)
    recorder.active=True
    for _ in range(100):
        entry=recorder.begin("empty")
        recorder.end(entry)
    torch.cuda.synchronize()
    entry=recorder.begin("exposed_sleep")
    time.sleep(.002)
    recorder.end(entry)
    torch.cuda._sleep(20_000_000)
    entry=recorder.begin("hidden_sleep")
    time.sleep(.001)
    recorder.end(entry)
    torch.cuda.synchronize()
    copy=torch.cuda.Stream()
    ready=torch.cuda.Event()
    with torch.cuda.stream(copy):
        torch.cuda._sleep(20_000_000)
        ready.record(copy)
    entry=recorder.begin("consumer_wait")
    recorder.stream.wait_event(ready)
    recorder.end(entry)
    torch.cuda.synchronize()
    rows=recorder.export()
    named={row["name"]:row for row in rows if row["name"]!="empty"}
    assert named["exposed_sleep"]["gpu_span_ms"]>1.5,named
    assert named["hidden_sleep"]["gpu_span_ms"]<.2,named
    assert named["consumer_wait"]["gpu_span_ms"]>1.,named
    recorder.active=False
    return rows
