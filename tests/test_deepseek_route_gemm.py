from __future__ import annotations

import pytest
import torch

from nanovllm.layers.fuse_moe.grouped_gemm import grouped_gemm_forward, route_gemm_forward


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


@pytest.mark.parametrize("n,k", [(2816, 2048), (2048, 1408)])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_route_gemm_graph_replay_uses_live_group_layout(monkeypatch, n, k, dtype):
    """Cache publication and rerouting change groups without recapturing."""
    torch.manual_seed(915)
    monkeypatch.setenv("NANOVLLM_DEEPSEEK_ROUTE_GEMM", "1")
    x = torch.randn(6, k, device="cuda", dtype=dtype)
    weights = torch.randn(42, n, k, device="cuda", dtype=dtype) * 0.02
    counts = torch.zeros(42, device="cuda", dtype=torch.int32)
    counts[0] = 6
    grouped_gemm_forward(x, weights, counts)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = grouped_gemm_forward(x, weights, counts)
    monkeypatch.setenv("NANOVLLM_DEEPSEEK_ROUTE_GEMM", "0")
    for slots in ([0, 1, 4, 11, 25, 41], [0, 0, 11, 11, 25, 25], [41] * 6):
        counts.copy_(torch.bincount(torch.tensor(slots, device="cuda"), minlength=42).int())
        x.normal_()
        graph.replay()
        expected = grouped_gemm_forward(x, weights, counts)
        assert torch.equal(actual, expected)


@pytest.mark.parametrize("n,k", [(2816, 2048), (2048, 1408)])
def test_route_gemm_inactive_rows_do_not_read_outside_weights(n, k):
    x = torch.randn(6, k, device="cuda", dtype=torch.bfloat16)
    weights = torch.randn(2, n, k, device="cuda", dtype=torch.bfloat16)
    counts = torch.tensor([0, 3], device="cuda", dtype=torch.int32)
    actual = route_gemm_forward(x, weights, counts)
    expected = grouped_gemm_forward(x[:3].contiguous(), weights, counts)
    assert torch.equal(actual[:3], expected)
    assert torch.count_nonzero(actual[3:]).item() == 0
    counts.zero_()
    assert torch.count_nonzero(route_gemm_forward(x, weights, counts)).item() == 0


def test_route_dispatch_preserves_empty_input_and_output_dtype(monkeypatch):
    monkeypatch.setenv("NANOVLLM_DEEPSEEK_ROUTE_GEMM", "1")
    weights = torch.randn(1, 2048, 1408, device="cuda", dtype=torch.bfloat16)
    counts = torch.zeros(1, device="cuda", dtype=torch.int32)
    empty = grouped_gemm_forward(torch.empty(0, 1408, device="cuda", dtype=torch.bfloat16), weights, counts)
    assert empty.shape == (0, 2048)
    x = torch.randn(1, 1408, device="cuda", dtype=torch.bfloat16)
    counts.fill_(1)
    actual = grouped_gemm_forward(x, weights, counts, dtype=torch.float32)
    assert actual.dtype == torch.float32
    monkeypatch.setenv("NANOVLLM_DEEPSEEK_ROUTE_GEMM", "0")
    assert torch.equal(actual, grouped_gemm_forward(x, weights, counts, dtype=torch.float32))
