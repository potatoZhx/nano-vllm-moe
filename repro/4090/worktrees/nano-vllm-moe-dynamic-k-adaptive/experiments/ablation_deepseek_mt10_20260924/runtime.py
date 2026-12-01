"""Narrow static-cache eager adapter, not an eager online-updater implementation.

Exact target steps reuse the production graph-compatible hybrid operators and
KT submit/sync interface WITHOUT capture or replay. Drafting uses the original
cache-only forward. Production deployments are unchanged.
"""
from collections import Counter
from contextlib import contextmanager


def first_moe(model):
    """DeepSeek layer 0 is dense; execution_mode belongs to routed MoE blocks."""
    for layer in model.model.layers:
        if hasattr(layer.mlp, "execution_mode") and hasattr(layer.mlp, "cpu_backend"):
            return layer.mlp
    raise AssertionError("No heterogeneous DeepSeek MoE block found")


def should_use_matched_target(mode, is_prefill, rows):
    return (mode == "verify" and 1 <= rows <= 7) or (mode == "normal" and not is_prefill and rows == 1)


@contextmanager
def matched_static_eager(enabled, counts):
    from nanovllm.models.deepseek_v2 import DeepseekV2ForCausalLM
    from nanovllm.utils.context import get_context
    had_own_forward = "forward" in DeepseekV2ForCausalLM.__dict__
    original = DeepseekV2ForCausalLM.forward

    def forward(model, input_ids, positions):
        first = first_moe(model)
        mode = getattr(first, "execution_mode", "normal")
        if enabled and should_use_matched_target(mode, get_context().is_prefill, input_ids.numel()):
            counts["matched_verify_eager" if mode == "verify" else "matched_decode_eager"] += 1
            return model.forward_graph_kt_hybrid(input_ids, positions)
        return original(model, input_ids, positions)

    if enabled:
        DeepseekV2ForCausalLM.forward = forward
    try:
        yield
    finally:
        if enabled:
            if had_own_forward:
                DeepseekV2ForCausalLM.forward = original
            else:
                delattr(DeepseekV2ForCausalLM, "forward")


@contextmanager
def suppress_inactive_route_diagnostic():
    """Apply equally before eager warmup and graph capture; preserve defaults."""
    from nanovllm.models.qwen3_moe import Qwen3MoeHeterogeneousSparseMoeBlock as Block
    marker = object()
    previous = getattr(Block, "_skip_expert_set_profile", marker)
    Block._skip_expert_set_profile = True
    try:
        yield
    finally:
        if previous is marker:
            delattr(Block, "_skip_expert_set_profile")
        else:
            Block._skip_expert_set_profile = previous


@contextmanager
def dispatch_counters(runner, counts):
    names = ("_replay_standard_graph", "_replay_draft_graph", "_run_verify_with_kt_hybrid_graph",
             "_run_verify_with_kt_hybrid_segment_graph", "run_draft", "run_verify")
    originals = {name: getattr(runner, name) for name in names}
    for name, original in originals.items():
        def counted(*args, _name=name, _original=original, **kwargs):
            counts[_name] += 1
            return _original(*args, **kwargs)
        setattr(runner, name, counted)
    try:
        yield
    finally:
        for name, original in originals.items():
            setattr(runner, name, original)


def placements(runner):
    return {str(layer): dict(count=c.num_slots, experts=list(c.slot_to_expert))
            for layer, c in runner.layer_caches.items()}


def control_check(runner):
    """Fixed-input operator reference, outside request timing; no graph capture."""
    import torch
    block = first_moe(runner.model)
    backend = block.cpu_backend
    mode = block.execution_mode
    checks = []
    try:
        block.execution_mode = "normal"
        # Model initialization creates reusable inference tensors. Match the
        # engine's inference-mode scope when touching those buffers here.
        with torch.inference_mode():
            for n in (1, 5):
                torch.manual_seed(1400+n)
                hidden = torch.randn(n, backend.hidden_size, device="cuda", dtype=torch.bfloat16)
                # The generic eager implementation is an independent route-plan reference.
                reference = block(hidden).clone()
                actual = block.forward_verify_kt_hybrid(hidden).clone()
                torch.cuda.synchronize()
                assert torch.isfinite(reference).all() and torch.isfinite(actual).all()
                torch.testing.assert_close(actual, reference, rtol=0.025, atol=0.025)
                checks.append(dict(tokens=n, max_abs=float((actual-reference).abs().max()),
                                   rtol=0.025, atol=0.025, finite=True))
    finally:
        block.execution_mode = mode
        block.consume_profile()
    return dict(passed=True, checks=checks, no_capture_or_replay=True)
