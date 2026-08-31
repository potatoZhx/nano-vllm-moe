from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from benchmarks.eval_tpot.cases import build_cases
from benchmarks.eval_tpot.config import parse_args
from benchmarks.eval_tpot.runtime import build_llm_kwargs
from nanovllm.config import build_config
from nanovllm.config.cli import parse_and_resolve
from nanovllm.expert.cache import LayerExpertCache
from nanovllm.expert.placement import build_verify_graph_safe_plan_gpu


QWEN = "/data1/models/Qwen3-30B-A3B"
DEEPSEEK = "/data1/models/DeepSeek-V2-Lite"


def _cache(device: torch.device) -> LayerExpertCache:
    cache = LayerExpertCache(
        num_experts=6,
        slots_per_layer=2,
        gate_up_shape=(2, 2),
        down_shape=(2, 2),
        device=device,
        dtype=torch.float32,
    )
    cache.put_to_slot(0, 0, torch.zeros(2, 2), torch.zeros(2, 2))
    cache.put_to_slot(1, 1, torch.ones(2, 2), torch.ones(2, 2))
    return cache


def _inputs(device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    selected = torch.tensor(
        [[1, 4], [0, 5], [1, 0]],
        dtype=torch.int64,
        device=device,
    )
    weights = torch.tensor(
        [[0.7, 0.3], [0.6, 0.4], [0.55, 0.45]],
        dtype=torch.float32,
        device=device,
    )
    return selected, weights


def _plan(device: torch.device, *, compact: bool):
    selected, weights = _inputs(device)
    return build_verify_graph_safe_plan_gpu(
        layer_idx=0,
        selected_experts=selected,
        routing_weights=weights,
        expert_cache=_cache(device),
        num_experts=6,
        compact_gpu_routes=compact,
    )


def test_compact_plan_keeps_fixed_shape_and_deterministic_active_first_order():
    first = _plan(torch.device("cpu"), compact=True)
    second = _plan(torch.device("cpu"), compact=True)

    assert first.gpu_route_indices.tolist() == [2, 5, 0, 4, 1, 3]
    assert first.gpu_route_indices.numel() == 6
    assert first.gpu_m_sizes.tolist() == [2, 2]
    assert int(first.gpu_m_sizes.sum()) == 4
    assert torch.equal(first.gpu_route_indices, second.gpu_route_indices)
    assert torch.equal(first.gpu_m_sizes, second.gpu_m_sizes)

    reordered_active = (~first.cpu_route_mask).index_select(
        0,
        first.gpu_route_indices,
    )
    assert reordered_active.tolist() == [True, True, True, True, False, False]


def test_compact_inactive_tail_zeroing_matches_full_route_numerics():
    device = torch.device("cpu")
    selected, weights = _inputs(device)
    cache = _cache(device)
    plan = build_verify_graph_safe_plan_gpu(
        layer_idx=0,
        selected_experts=selected,
        routing_weights=weights,
        expert_cache=cache,
        num_experts=6,
        compact_gpu_routes=True,
    )
    expert_values = torch.tensor(
        [
            [1.0, 2.0, 3.0],
            [4.0, 5.0, 6.0],
            [7.0, 8.0, 9.0],
            [10.0, 11.0, 12.0],
            [13.0, 14.0, 15.0],
            [16.0, 17.0, 18.0],
        ]
    )
    flat_selected = selected.reshape(-1)
    flat_weights = weights.reshape(-1)
    route_order = plan.gpu_route_indices
    active_mask = (~plan.cpu_route_mask).index_select(0, route_order).unsqueeze(-1)

    gpu_out = expert_values.index_select(
        0,
        flat_selected.index_select(0, route_order),
    )
    gpu_out = gpu_out * flat_weights.index_select(0, route_order).unsqueeze(-1)
    gpu_out = torch.where(
        active_mask,
        gpu_out,
        torch.full_like(gpu_out, torch.nan),
    )
    gpu_out = torch.where(active_mask, gpu_out, torch.zeros_like(gpu_out))
    assert torch.equal(gpu_out[-2:], torch.zeros_like(gpu_out[-2:]))

    route_buffer = torch.zeros(6, 3)
    route_buffer.index_copy_(0, route_order, gpu_out)
    cpu_mask = plan.cpu_route_mask
    route_buffer[cpu_mask] = (
        expert_values.index_select(0, flat_selected[cpu_mask])
        * flat_weights[cpu_mask].unsqueeze(-1)
    )
    actual = route_buffer.view(3, 2, 3).sum(dim=1)
    expected = (
        expert_values.index_select(0, flat_selected)
        * flat_weights.unsqueeze(-1)
    ).view(3, 2, 3).sum(dim=1)
    torch.testing.assert_close(actual, expected, rtol=0.0, atol=0.0)


def test_disabled_plan_preserves_legacy_full_route_groups():
    plan = _plan(torch.device("cpu"), compact=False)
    assert plan.gpu_route_indices.tolist() == [1, 2, 5, 0, 3, 4]
    assert plan.gpu_m_sizes.tolist() == [3, 3]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_compact_plan_replays_in_cuda_graph_with_fixed_outputs():
    device = torch.device("cuda")
    cache = _cache(device)
    selected, weights = _inputs(device)

    warmup_stream = torch.cuda.Stream(device=device)
    warmup_stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(warmup_stream):
        for _ in range(3):
            build_verify_graph_safe_plan_gpu(
                0,
                selected,
                weights,
                cache,
                6,
                compact_gpu_routes=True,
            )
    torch.cuda.current_stream(device).wait_stream(warmup_stream)

    route_output = torch.empty(6, dtype=torch.int64, device=device)
    size_output = torch.empty(2, dtype=torch.int32, device=device)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        plan = build_verify_graph_safe_plan_gpu(
            0,
            selected,
            weights,
            cache,
            6,
            compact_gpu_routes=True,
        )
        route_output.copy_(plan.gpu_route_indices)
        size_output.copy_(plan.gpu_m_sizes)

    graph.replay()
    torch.cuda.synchronize(device)
    assert route_output.cpu().tolist() == [2, 5, 0, 4, 1, 3]
    assert size_output.cpu().tolist() == [2, 2]


def test_config_cli_benchmark_wiring_and_qwen_scope(tmp_path):
    default, _ = build_config(QWEN, config="generic")
    assert default.verify_compact_gpu_routes is False
    enabled, _ = build_config(
        QWEN,
        config="generic",
        verify_compact_gpu_routes=True,
    )
    assert enabled.verify_compact_gpu_routes is True

    with pytest.raises(ValueError, match="does not apply"):
        build_config(
            DEEPSEEK,
            config="generic",
            verify_compact_gpu_routes=True,
        )

    _, resolution = parse_and_resolve(
        [
            "--model",
            QWEN,
            "--config",
            "generic",
            "--verify-compact-gpu-routes",
            "true",
        ]
    )
    assert resolution.values["verify_compact_gpu_routes"] is True

    args = parse_args(
        [
            "--output-dir",
            str(tmp_path),
            "--optimized-config",
            "none",
            "--verify-compact-gpu-routes",
            "true",
        ]
    )
    kwargs = build_llm_kwargs(args, build_cases(args)[0], 0, num_experts=128)
    assert kwargs["verify_compact_gpu_routes"] is True


def test_qwen_model_propagates_compact_mode_to_each_moe_block():
    from nanovllm.models.qwen3_moe import (
        Qwen3MoeForCausalLM,
        Qwen3MoeHeterogeneousSparseMoeBlock,
    )

    block = Qwen3MoeHeterogeneousSparseMoeBlock.__new__(
        Qwen3MoeHeterogeneousSparseMoeBlock
    )
    torch.nn.Module.__init__(block)
    block.enable_heterogeneous = MagicMock()
    model = SimpleNamespace(
        model=SimpleNamespace(layers=[SimpleNamespace(mlp=block)])
    )
    cache = _cache(torch.device("cpu"))

    Qwen3MoeForCausalLM.enable_heterogeneous_mode(
        model,
        layer_caches={0: cache},
        cpu_expert_pool={0: {}},
        verify_compact_gpu_routes=True,
    )

    assert block.enable_heterogeneous.call_args.kwargs[
        "verify_compact_gpu_routes"
    ] is True
