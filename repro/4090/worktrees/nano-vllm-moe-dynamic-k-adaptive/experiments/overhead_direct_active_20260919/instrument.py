"""Process-local, reversible timing of the current Dynamic-K host code.

Only the benchmark uses the instrumented method. No production source is edited.
The original AST is recovered exactly when the inserted timing nodes are removed.
"""
from __future__ import annotations

import ast
import copy
import inspect
import statistics
import textwrap
import time
from collections import defaultdict


class Recorder:
    def __init__(self):
        self.samples = defaultdict(list)

    def record(self, name, started):
        elapsed = time.perf_counter_ns() - started
        self.samples[name].append(elapsed)

    def reset(self):
        self.samples.clear()

    def export(self):
        return {name: list(values) for name, values in self.samples.items()}


def assignment(name):
    def match(node):
        if isinstance(node, ast.Assign):
            return any(isinstance(t, ast.Name) and t.id == name for t in node.targets)
        return isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id == name
    return match


def call_statement(name):
    def match(node):
        return isinstance(node, ast.Expr) and isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Attribute) and node.value.func.attr == name
    return match


def wrap_range(body, name, start, end, spans, include_end=False):
    starts = [i for i, n in enumerate(body) if start(n)]
    ends = [i for i, n in enumerate(body) if end(n)]
    assert len(starts) == len(ends) == 1, (name, starts, ends)
    first, last = starts[0], ends[0] + int(include_end)
    assert first < last, name
    original = body[first:last]
    template = ast.parse(
        f"_overhead_start_{name} = _overhead_clock()\n"
        "try:\n    pass\nfinally:\n"
        f"    _overhead_record('{name}', _overhead_start_{name})\n"
    ).body
    template[0]._overhead_inserted = True
    template[1]._overhead_wrapper = True
    template[1].body = original
    spans.append(dict(name=name, first_line=original[0].lineno, last_line=original[-1].end_lineno))
    body[first:last] = template


class StripTimers(ast.NodeTransformer):
    def visit_Assign(self, node):
        return None if getattr(node, "_overhead_inserted", False) else self.generic_visit(node)

    def visit_Try(self, node):
        if getattr(node, "_overhead_wrapper", False):
            return [self.visit(child) for child in node.body]
        return self.generic_visit(node)


def instrument_method(original, recorder):
    source = textwrap.dedent(inspect.getsource(original))
    tree = ast.parse(source)
    reference = ast.dump(tree, include_attributes=False)
    fn = tree.body[0]
    loop = next(n for n in fn.body if isinstance(n, ast.For) and isinstance(n.target, ast.Name) and n.target.id == "step_idx")
    spans = []
    # Actual cost forecasting and stop/continue evaluation, including its
    # diagnostic bookkeeping, once per proposed draft token.
    wrap_range(loop.body, "decision", assignment("stop"),
               lambda n: isinstance(n, ast.If) and isinstance(n.test, ast.Name) and n.test.id == "stop", spans)
    # Host signal parsing/guarding excludes token append and trace-map storage.
    wrap_range(loop.body, "signal_processing", call_statement("_record_tpot_draft_cost"),
               lambda n: isinstance(n, ast.For) and isinstance(n.target, ast.Tuple), spans)
    wrap_range(loop.body, "step_prepare", assignment("candidate_len"), assignment("draft_result"), spans)
    wrap_range(fn.body, "round_setup", assignment("draft_tokens_map"), assignment("draft_loop_t0"), spans)
    wrap_range(fn.body, "cost_feedback", assignment("verify_history_cost_prediction_ms"),
               call_statement("_record_tpot_verify_cost"), spans, include_end=True)
    restored = StripTimers().visit(copy.deepcopy(tree))
    assert ast.dump(restored, include_attributes=False) == reference, "instrumentation changed original statements"
    ast.fix_missing_locations(tree)
    namespace = dict(original.__globals__)
    namespace.update(_overhead_clock=time.perf_counter_ns, _overhead_record=recorder.record)
    exec(compile(tree, original.__code__.co_filename + ":overhead", "exec"), namespace)
    patched = namespace[original.__name__]
    offset = inspect.getsourcelines(original)[1] - 1
    for span in spans:
        span["first_line"] += offset
        span["last_line"] += offset
    return patched, dict(spans=spans, ast_roundtrip_equal=True), ast.unparse(tree) + "\n"


def wrap_callable(original, name, recorder):
    def measured(*args, **kwargs):
        started = time.perf_counter_ns()
        try:
            return original(*args, **kwargs)
        finally:
            recorder.record(name, started)
    return measured


def timer_floor(repeats=20000):
    recorder = Recorder()
    empty = wrap_callable(lambda: None, "empty", recorder)
    start = time.perf_counter_ns()
    for _ in range(repeats):
        empty()
    elapsed = time.perf_counter_ns() - start
    return dict(samples=repeats, recorded_median_ns=statistics.median(recorder.samples["empty"]),
                full_wrapper_mean_ns=elapsed / repeats, subtraction_applied=False)
