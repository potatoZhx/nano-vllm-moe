import pytest
import torch

from nanovllm.expert.reroute_confidence import record_reroute_confidence


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA required"))])
def test_confidence_is_strictly_causal_and_per_token(device):
    p = torch.tensor([[0.75, 0.25], [0.75, 0.25]], device=device)
    original = torch.tensor([[0, 1], [0, 1]], device=device)
    executed = torch.tensor([[0, 2], [0, 1]], device=device)
    sums = torch.zeros(2, device=device)
    counts = torch.zeros(2, dtype=torch.int32, device=device)
    stats = torch.zeros(3, 2, 2, device=device)
    record_reroute_confidence(original, p, executed, p, sums, counts, stats, 0)
    # Own-layer deviation is 0.25 but own-layer confidence remains 1.
    assert stats[0].cpu().tolist() == [[0.25, 1.0], [0.0, 1.0]]
    record_reroute_confidence(original, p, original, p, sums, counts, stats, 1)
    assert stats[1].cpu().tolist() == [[0.0, 0.75], [0.0, 1.0]]
    record_reroute_confidence(original, p, executed, p, sums, counts, stats, 2)
    assert stats[2].cpu().tolist() == [[0.25, 0.875], [0.0, 1.0]]


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA required"))])
def test_weight_change_duplicate_execution_and_zero_execution(device):
    original = torch.tensor([[0, 1], [0, 1], [0, 1], [0, 1]], device=device)
    executed = torch.tensor([[1, 0], [0, 0], [0, 1], [2, 3]], device=device)
    p = torch.tensor([[0.75, 0.25]] * 4, device=device)
    q = torch.tensor([[0.25, 0.75], [0.5, 0.5], [0.0, 0.0], [0.75, 0.25]], device=device)
    sums = torch.zeros(4, device=device)
    counts = torch.zeros(4, dtype=torch.int32, device=device)
    stats = torch.zeros(1, 4, 2, device=device)
    record_reroute_confidence(original, p, executed, q, sums, counts, stats, 0)
    assert stats[0, :, 0].cpu().tolist() == [0.0, 0.25, 1.0, 1.0]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_capture_replay_resets_prefix_between_draft_tokens():
    original = torch.tensor([[0, 1]], device="cuda")
    executed = torch.tensor([[0, 2]], device="cuda")
    weights = torch.tensor([[0.5, 0.5]], device="cuda")
    sums = torch.zeros(1, device="cuda")
    counts = torch.zeros(1, dtype=torch.int32, device="cuda")
    stats = torch.zeros(2, 1, 2, device="cuda")
    def token():
        sums.zero_()
        counts.zero_()
        record_reroute_confidence(original, weights, executed, weights, sums, counts, stats, 0)
        record_reroute_confidence(original, weights, executed, weights, sums, counts, stats, 1)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        token()
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        token()
    for _ in range(3):
        graph.replay()
        assert stats[:, 0, 1].cpu().tolist() == [1.0, 0.5]


@pytest.mark.parametrize("backend", ["torch", "numpy"])
@pytest.mark.parametrize("mode", ["baseline_staging", "draft_segment_indexed"])
def test_metadata_confidence_survives_partial_offload_and_host_reuse(backend, mode):
    from types import SimpleNamespace
    from unittest.mock import patch
    from nanovllm.expert.runtime_meta import ModelRuntimeMetaRecorder

    config = SimpleNamespace(predictive_reroute_confidence=True,
                             prefetch_runtime_mode=mode, prefetch_metadata_cpu_backend=backend)
    recorder = ModelRuntimeMetaRecorder(config, SimpleNamespace(
        num_hidden_layers=2, num_experts_per_tok=2, num_experts=4))
    with patch("torch.cuda.is_available", return_value=False):
        recorder.arm(mode="draft", step_id=1, token_capacity=2, logical_token_count=1)
    ids = torch.tensor([[0, 1], [0, 1]])
    rerouted = torch.tensor([[0, 2], [2, 3]])
    weights = torch.tensor([[0.75, 0.25], [0.5, 0.5]])
    for layer in range(2):
        recorder.record_layer(layer, ids, weights)
        recorder.record_draft_reroute(layer, ids, weights, rerouted, weights)
    handle = recorder.offload_async(None, layer_start_idx=1, layer_end_idx=2)
    out = recorder.collect(handle)
    assert set(out) == {1}
    assert out[1].draft_reroute_deviation == 0.25
    assert out[1].draft_route_confidence == 0.75  # padded row with TV=1 excluded
    host = recorder.host_buffers[("draft", 2)]
    assert handle.buffer_bytes == sum(t[1:2].numel() * t.element_size() for t in host.values())
    host["draft_reroute_stats"].zero_()
    assert out[1].draft_route_confidence == 0.75
    with patch("torch.cuda.is_available", return_value=False):
        recorder.arm(mode="draft", step_id=2, token_capacity=2, logical_token_count=1)
    recorder.record_draft_reroute(0, ids, weights, rerouted, weights)
    assert recorder.device_buffers[("draft", 2)]["draft_reroute_stats"][0, 0, 1] == 1
