"""Pure offload must not inherit the legacy slots=0/full-cache semantics."""
from types import SimpleNamespace

import pytest
import torch

from nanovllm.config import build_config
from nanovllm.config.cli import parse_and_resolve
from nanovllm.expert.cache import LayerExpertCache
from nanovllm.layers.fuse_moe.kt_direct_backend import KtDirectCpuMoeBackend
from nanovllm.models.qwen3_moe import Qwen3MoeHeterogeneousSparseMoeBlock
from nanovllm.utils.heterogeneous_loader import HeterogeneousModelLoader


MODEL = "/data1/models/Qwen3-30B-A3B"


def overrides(**kw):
    return dict(inference_mode="heter", cpu_expert_backend="kt_direct",
                spec_verify_miss_policy="cpu", heterogeneous_gpu_cache_enabled=False, **kw)


def test_config_default_and_cli():
    cfg, _ = build_config(MODEL, config="generic")
    assert cfg.heterogeneous_gpu_cache_enabled and cfg.heterogeneous_slots_per_layer == 0
    cfg, _ = build_config(MODEL, config="generic", **overrides())
    assert not cfg.heterogeneous_gpu_cache_enabled
    assert cfg.cpu_expert_execution_enabled
    _, resolution = parse_and_resolve([
        "--model", MODEL, "--config", "generic", "--inference-mode", "heter",
        "--cpu-expert-backend", "kt_direct", "--spec-verify-miss-policy", "cpu",
        "--heterogeneous-gpu-cache-enabled", "false"])
    assert resolution.values["heterogeneous_gpu_cache_enabled"] is False


@pytest.mark.parametrize("change", [
    {"inference_mode": "spec"}, {"inference_mode": "standard"},
    {"cpu_expert_backend": "torch"}, {"spec_verify_miss_policy": "cache_fill"},
    {"spec_enable_prefetch": True}, {"heterogeneous_slots_per_layer_list": [2]},
    {"heterogeneous_slot_allocation": "profile_weighted"},
])
def test_invalid_combinations(change):
    values = overrides()
    values.update(change)
    with pytest.raises((ValueError, AssertionError)):
        build_config(MODEL, config="generic", **values)


def test_loader_real_zero_storage_and_legacy_zero_full(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    pool = {1: {i: {"gate_up": torch.zeros(8, 4), "down": torch.zeros(4, 4)} for i in range(4)}}
    cfg = SimpleNamespace(hf_config=SimpleNamespace(torch_dtype=torch.float32),
                          cpu_expert_pin_memory=False, heterogeneous_slots_per_layer=0,
                          heterogeneous_gpu_cache_enabled=True)
    loader = HeterogeneousModelLoader(cfg)
    assert loader._init_layer_caches(pool)[1].num_slots == 4
    cfg.heterogeneous_gpu_cache_enabled = False
    caches = loader._init_layer_caches(pool)
    loader._load_initial_placement(caches, pool)
    cache = caches[1]
    assert cache.num_slots == 0 and cache.num_staging_slots == 0
    assert cache.gate_up_buffer.shape == (0, 8, 4)
    assert cache.down_buffer.shape == (0, 4, 4)
    assert cache.gate_up_buffer.untyped_storage().nbytes() == 0
    assert cache.down_buffer.untyped_storage().nbytes() == 0
    assert cache.slot_to_expert == [] and cache.expert_to_slot == {}
    assert not cache.cached_expert_mask.any()
    slots, hits = cache.remap_experts_to_slots(torch.tensor([[0, 0, 3], [3, 1, 1]]))
    assert slots.eq(-1).all() and not hits.any()


def test_empty_cache_cannot_stage():
    with pytest.raises(ValueError, match="prefetch"):
        LayerExpertCache(num_experts=4, slots_per_layer=0, gate_up_shape=(8, 4),
                         down_shape=(4, 4), device=torch.device("cpu"), dtype=torch.float32,
                         gpu_cache_enabled=False, enable_prefetch=True)


@pytest.mark.parametrize("n", [1, 3, 6, 8])
def test_all_cpu_chunks_original_routes_without_buffer_alias(n):
    class Backend:
        max_tokens = 3
        buffer = torch.empty(3, 2)
        calls = []

        def begin_forward_graph_verify(self, hidden, ids, weights, *, include_gpu_cached_routes):
            assert include_gpu_cached_routes
            assert len(hidden) <= self.max_tokens
            self.calls.append(ids.clone())
            self.buffer[:len(hidden)].copy_(hidden * weights.sum(-1, keepdim=True))

        def finish_forward_graph_verify(self, hidden):
            return self.buffer[:len(hidden)]

    backend = Backend()
    hidden = torch.arange(n*2).float().view(n, 2)
    ids = torch.tensor([[1, 1]] * n)  # repeated expert routes must not be deduplicated
    weights = torch.tensor([[0.25, 0.75]] * n)
    actual = KtDirectCpuMoeBackend.forward_all_cpu(backend, hidden, ids, weights)
    torch.testing.assert_close(actual, hidden)
    torch.testing.assert_close(torch.cat(backend.calls), ids)


def test_zero_cache_graph_skips_gpu_plan(monkeypatch):
    from test_all_cpu_verify import _block
    block, hidden, expected, recorder, backend = _block(torch.device("cpu"))
    block.verify_all_cpu_experts = False
    block.expert_cache = SimpleNamespace(num_slots=0)
    def forbidden(**kw):
        raise AssertionError("zero-cache offload entered GPU plan")
    monkeypatch.setattr("nanovllm.models.qwen3_moe.build_verify_graph_safe_plan_gpu", forbidden)
    actual = Qwen3MoeHeterogeneousSparseMoeBlock.forward_verify_kt_hybrid(block, hidden)
    torch.testing.assert_close(actual, expected)
    assert backend.include_gpu_cached_routes and recorder.kwargs["uncached_route_mask"].all()
