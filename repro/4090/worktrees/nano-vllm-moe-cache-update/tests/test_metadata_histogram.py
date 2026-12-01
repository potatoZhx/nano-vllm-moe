"""Compare fused decode metadata with the original recorder, including replays."""
import os
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from nanovllm.expert.runtime_meta import ModelRuntimeMetaRecorder


def recorder(backend, *, experts=128, top_k=8, mode='verify_kt_hybrid', capacity=8, logical=5, omit=False):
    with patch.dict(os.environ, {'NANOVLLM_VERIFY_COST_MODEL_PROFILE': '1',
                                'NANOVLLM_VERIFY_METADATA_LIGHTWEIGHT': '1' if omit else '0'}):
        result = ModelRuntimeMetaRecorder(
            SimpleNamespace(prefetch_runtime_mode='draft_segment_indexed', prefetch_metadata_gpu_backend=backend),
            SimpleNamespace(num_hidden_layers=2, num_experts_per_tok=top_k, num_experts=experts))
    result.arm(mode, 1, capacity, logical)
    return result


def check_buffers(left, right):
    keys = ('activation_count', 'score_sum', 'execution_activation_count', 'expert_status', 'token_count')
    a, b = left.device_buffers[left.active_key], right.device_buffers[right.active_key]
    for key in keys:
        assert (key in a) == (key in b)
        if key not in a:
            continue
        torch.testing.assert_close(a[key], b[key], rtol=5e-6 if key == 'score_sum' else 0,
                                   atol=3e-6 if key == 'score_sum' else 0, equal_nan=True)


def test_cpu_recorder_falls_back_with_gpu_option_enabled():
    with patch('torch.cuda.is_available', return_value=False):
        a, b = recorder('torch'), recorder('triton')
    selected = torch.arange(64).reshape(8, 8) % 17
    weights = torch.rand(8, 8)
    misses = (selected.reshape(-1) % 3 == 0)
    for r in (a, b):
        r.record_layer(1, selected, weights, misses)
    check_buffers(a, b)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@pytest.mark.parametrize('tokens,logical,top_k,experts', [(1, 1, 8, 128), (8, 5, 8, 128),
    (10, 7, 8, 128), (17, 9, 4, 37), (32, 16, 16, 256)])
@pytest.mark.parametrize('dtype', [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize('mode,omit', [('draft', False), ('verify_kt_hybrid', False), ('verify_kt_hybrid', True)])
def test_fused_histogram_matches_complete_logical_and_execution_buffers(tokens, logical, top_k, experts, dtype, mode, omit):
    args = dict(experts=experts, top_k=top_k, mode=mode, capacity=tokens, logical=logical, omit=omit)
    a, b = recorder('torch', **args), recorder('triton', **args)
    selected = torch.randint(experts, (tokens, top_k), dtype=torch.int64, device='cuda')
    weights = torch.rand(tokens, top_k, device='cuda', dtype=dtype)
    misses = (selected.reshape(-1) % 3 == 0)
    for r in (a, b):
        r.record_layer(1, selected, weights, misses)
    check_buffers(a, b)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@pytest.mark.parametrize('mode', ['draft', 'verify_kt_hybrid'])
@pytest.mark.parametrize('nan_padding', [False, True])
def test_graph_replay_reads_current_logical_count_and_overwrites_old_histograms(mode, nan_padding):
    a = recorder('torch', mode=mode, capacity=10)
    b = recorder('triton', mode=mode, capacity=10)
    selected = (torch.arange(64, device='cuda').reshape(8, 8) % 19).to(torch.int64)
    weights = torch.rand(8, 8, device='cuda')
    if nan_padding:
        weights[7, 0] = float('nan')
    misses = (selected.reshape(-1) % 3 == 0)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graphs = []
    for r in (a, b):
        with torch.cuda.stream(stream):
            for _ in range(3):
                r.record_layer(1, selected, weights, misses)
        stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            r.record_layer(1, selected, weights, misses)
        graphs.append(graph)
    for logical in (0, 1, 5, 8, 10, 2):
        for r, graph in zip((a, b), graphs):
            dev = r.device_buffers[r.active_key]
            dev['token_count_capture_value'].fill_(logical)
            graph.replay()
        torch.cuda.synchronize()
        check_buffers(a, b)
        assert b.device_buffers[b.active_key]['token_count'][1].item() == logical


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
def test_large_and_noncontiguous_inputs_use_original_recorder():
    for tokens, noncontiguous in [(64, False), (8, True)]:
        a, b = recorder('torch', capacity=tokens), recorder('triton', capacity=tokens)
        selected = torch.randint(128, (8, tokens), device='cuda').T
        weights = torch.rand(8, tokens, device='cuda').T
        if not noncontiguous:
            selected, weights = selected.contiguous(), weights.contiguous()
        for r in (a, b):
            r.record_layer(1, selected, weights)
        check_buffers(a, b)
