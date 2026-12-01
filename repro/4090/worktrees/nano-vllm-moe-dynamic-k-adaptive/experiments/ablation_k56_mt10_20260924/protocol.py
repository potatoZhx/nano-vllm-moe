"""Isolated K=5/6 variants of the frozen model-specific K=4 smoke protocols."""
from collections import Counter
from functools import partial
import importlib.util
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MODELS = ("deepseek", "qwen")
FIXED_KS = (5, 6)
RUNGS = ("A0_offload_eager", "A1_static_cache", "A2_draft_eager", "A3_cuda_graph",
         "A4_rerouting", "A5_updater", "A6_profiled_slots", "A7_dynamic_k")
PYTHON = "/home/linke/miniconda3/envs/nano_moe_refactor/bin/python"


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def base_directory(model_key):
    assert model_key in MODELS
    return ROOT / f"experiments/ablation_{model_key}_mt10_20260924"


def trace_counts(traces, rung, *, fixed_k, dynamic_min, dynamic_max, output_tokens=512):
    i = RUNGS.index(rung)
    hist, drafted, accepted = Counter(), 0, 0
    for trace in traces:
        assert len(trace["sequences"]) == 1
        seq = trace["sequences"][0]
        k, a = int(seq["drafted_tokens"]), int(seq["accepted_draft_tokens"])
        remaining = max(0, int(seq["remaining_before"])-1)
        assert 0 <= a <= k <= min(remaining, dynamic_max if i == 7 else fixed_k)
        if i == 7:
            assert k >= min(dynamic_min, remaining)
        else:
            assert k == min(fixed_k, remaining)
        hist[str(k)] += 1
        drafted += k
        accepted += a
    assert (bool(traces) and accepted + len(traces) + 1 == output_tokens) if i >= 2 else not traces
    return dict(chosen_k=dict(hist), drafted=drafted, accepted=accepted, rounds=len(traces))


def control_check(runner, *, verify_tokens):
    """Reference check covers the actual K+1 verify shape, outside timed requests."""
    import torch
    block = next(layer.mlp for layer in runner.model.model.layers
                 if hasattr(layer.mlp, "execution_mode") and hasattr(layer.mlp, "cpu_backend"))
    mode, checks = block.execution_mode, []
    try:
        block.execution_mode = "normal"
        with torch.inference_mode():
            for n in (1, verify_tokens):
                torch.manual_seed(1400+n)
                hidden = torch.randn(n, block.cpu_backend.hidden_size, device="cuda", dtype=torch.bfloat16)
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


def build(model_key, fixed_k):
    assert model_key in MODELS and fixed_k in FIXED_KS
    directory = base_directory(model_key)
    c = load_module(f"{model_key}_k{fixed_k}_common", directory / "common.py")
    runtime = load_module(f"{model_key}_k{fixed_k}_runtime", directory / "runtime.py")
    original_overrides, original_hashes = c.overrides, c.source_hashes
    c.HERE, c.MODEL_KEY, c.FIXED_K = HERE, model_key, fixed_k
    c.DYNAMIC_MIN, c.DYNAMIC_MAX = (3, 6) if model_key == "deepseek" else (1, 9)

    def overrides(rung):
        values = original_overrides(rung)
        # A0/A1 do not draft. Keep their inactive K field unchanged as well.
        if 2 <= RUNGS.index(rung) <= 6:
            values["max_draft_tokens"] = fixed_k
        # A7 is an independent rerun of the unchanged native Dynamic K system.
        return values

    def source_hashes():
        hashes = original_hashes()
        extra = {ROOT / "tests/test_ablation_k56_mt10.py", HERE / "README.md"}
        for key in MODELS:
            extra.update(base_directory(key).glob("*.py"))
        hashes.update({str(p): c.sha(p) for p in sorted(extra)})
        return hashes

    c.overrides, c.source_hashes = overrides, source_hashes
    c.trace_counts = partial(trace_counts, fixed_k=fixed_k,
                            dynamic_min=c.DYNAMIC_MIN, dynamic_max=c.DYNAMIC_MAX)
    runtime.control_check = partial(control_check, verify_tokens=fixed_k+1)
    return c, runtime
