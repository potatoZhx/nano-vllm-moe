from types import SimpleNamespace

import pytest
import torch

from benchmarks.eval_tpot.cases import build_cases
from benchmarks.eval_tpot.config import parse_args
from benchmarks.eval_tpot.runtime import build_llm_kwargs
from nanovllm.config import build_config
from nanovllm.config.cli import parse_and_resolve
from nanovllm.models.qwen3_moe import Qwen3MoeHeterogeneousSparseMoeBlock


QWEN = "/data1/models/Qwen3-30B-A3B"
DEEPSEEK = "/data1/models/DeepSeek-V2-Lite"


class _Backend:
    def __init__(self, output: torch.Tensor):
        self.output = output
        self.include_gpu_cached_routes = None

    def begin_forward_graph_verify(
        self,
        hidden_states,
        selected_experts,
        routing_weights,
        *,
        include_gpu_cached_routes=False,
    ):
        self.include_gpu_cached_routes = bool(include_gpu_cached_routes)
        self.selected_experts = selected_experts.clone()
        self.routing_weights = routing_weights.clone()

    def finish_forward_graph_verify(self, hidden_states):
        return self.output


class _Recorder:
    def record_layer(self, **kwargs):
        self.kwargs = kwargs


def _block(device: torch.device):
    hidden = torch.tensor(
        [[1.0, 0.0], [0.0, 1.0]],
        dtype=torch.float32,
        device=device,
    )
    logits = torch.tensor(
        [[4.0, 3.0, 2.0, 1.0], [1.0, 2.0, 3.0, 4.0]],
        device=device,
    )
    output = torch.tensor(
        [[10.0, 11.0], [12.0, 13.0]],
        device=device,
    )
    recorder = _Recorder()
    backend = _Backend(output)
    block = SimpleNamespace(
        layer_idx=0,
        gate=lambda _: logits,
        num_selected=2,
        norm_topk_prob=True,
        verify_all_cpu_experts=True,
        verify_compact_gpu_routes=False,
        _graph_kt_cpu_route_count=torch.zeros((), dtype=torch.int64, device=device),
        _graph_kt_active_route_count=torch.zeros((), dtype=torch.int64, device=device),
        runtime_meta_recorder=recorder,
        cpu_backend=backend,
    )
    return block, hidden, output, recorder, backend


def test_all_cpu_forward_routes_every_expert_and_records_all_misses():
    block, hidden, expected, recorder, backend = _block(torch.device("cpu"))
    actual = Qwen3MoeHeterogeneousSparseMoeBlock.forward_verify_kt_hybrid(
        block,
        hidden,
    )

    torch.testing.assert_close(actual, expected)
    assert backend.include_gpu_cached_routes is True
    assert recorder.kwargs["uncached_route_mask"].tolist() == [True] * 4
    assert int(block._graph_kt_cpu_route_count) == 4
    assert int(block._graph_kt_active_route_count) == 4


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_all_cpu_forward_is_cuda_graph_capturable():
    block, hidden, expected, _, _ = _block(torch.device("cuda"))
    block.runtime_meta_recorder = None
    output = torch.empty_like(expected)

    for _ in range(3):
        output.copy_(
            Qwen3MoeHeterogeneousSparseMoeBlock.forward_verify_kt_hybrid(
                block,
                hidden,
            )
        )
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output.copy_(
            Qwen3MoeHeterogeneousSparseMoeBlock.forward_verify_kt_hybrid(
                block,
                hidden,
            )
        )
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(output, expected)
    assert int(block._graph_kt_cpu_route_count) == 4


def _required_overrides():
    return {
        "inference_mode": "spec",
        "cpu_expert_backend": "kt_direct",
        "spec_verify_miss_policy": "cpu",
        "verify_cuda_graph": True,
        "verify_all_cpu_experts": True,
    }


def test_config_cli_benchmark_wiring_and_qwen_scope(tmp_path):
    default, _ = build_config(QWEN, config="generic")
    assert default.verify_all_cpu_experts is False
    enabled, _ = build_config(QWEN, config="generic", **_required_overrides())
    assert enabled.verify_all_cpu_experts is True

    with pytest.raises(ValueError, match="does not apply"):
        build_config(DEEPSEEK, config="generic", **_required_overrides())

    cli = [
        "--model",
        QWEN,
        "--config",
        "generic",
        "--inference-mode",
        "spec",
        "--cpu-expert-backend",
        "kt_direct",
        "--spec-verify-miss-policy",
        "cpu",
        "--verify-cuda-graph",
        "true",
        "--verify-all-cpu-experts",
        "true",
    ]
    _, resolution = parse_and_resolve(cli)
    assert resolution.values["verify_all_cpu_experts"] is True

    args = parse_args(
        [
            "--output-dir",
            str(tmp_path),
            "--optimized-config",
            "none",
            "--verify-all-cpu-experts",
            "true",
            "--verify-cuda-graph",
            "true",
        ]
    )
    kwargs = build_llm_kwargs(args, build_cases(args)[0], 0, num_experts=128)
    assert kwargs["verify_all_cpu_experts"] is True


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"inference_mode": "heter"}, "inference_mode"),
        ({"cpu_expert_backend": "torch"}, "cpu_expert_backend"),
        ({"spec_verify_miss_policy": "cache_fill"}, "spec_verify_miss_policy"),
        ({"verify_cuda_graph": False}, "verify_cuda_graph"),
        ({"verify_compact_gpu_routes": True}, "mutually exclusive"),
    ],
)
def test_invalid_all_cpu_configurations_are_rejected(override, message):
    values = _required_overrides()
    values.update(override)
    with pytest.raises((ValueError, AssertionError), match=message):
        build_config(QWEN, config="generic", **values)
