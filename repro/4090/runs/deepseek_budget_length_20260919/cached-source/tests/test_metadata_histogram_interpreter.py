"""CPU algebra checks for the actual Triton kernel; CUDA tests cover compilation/replay.

Run with TRITON_INTERPRET=1 CUDA_VISIBLE_DEVICES='' to avoid consuming a GPU.
"""
import os

import pytest
import torch

from nanovllm.expert.metadata_histogram import _record_histogram

pytestmark = pytest.mark.skipif(os.getenv('TRITON_INTERPRET') != '1', reason='Triton interpreter only')


@pytest.mark.parametrize('tokens,k,experts', [(1, 8, 128), (8, 8, 128), (17, 4, 37), (32, 16, 256)])
@pytest.mark.parametrize('score,status,execution', [(True, True, True), (True, False, False),
                                                (False, True, False), (False, False, False)])
@pytest.mark.parametrize('capturing', [False, True])
def test_interpreted_kernel_matches_scatter_reference(tokens, k, experts, score, status, execution, capturing):
    import triton
    torch.manual_seed(tokens)
    ids = torch.randint(experts, (tokens, k), dtype=torch.int64)
    weights = torch.rand(tokens, k)
    weights[-1, 0] = float('nan')
    misses = ids.reshape(-1) % 3 == 0
    for logical in ([0, 1, tokens // 2, tokens, tokens + 2] if capturing else [1, tokens]):
        counts = torch.full((2, experts), 13, dtype=torch.int32)
        scores = torch.full((2, experts), 13.)
        executions = torch.full_like(counts, 13)
        statuses = torch.full((2, experts), 13, dtype=torch.int8)
        ntokens = torch.full((2,), 13, dtype=torch.int32)
        live = torch.tensor([logical], dtype=torch.int32)
        _record_histogram[(triton.cdiv(experts, 16),)](
            ids, weights, misses, counts, scores, executions, statuses, ntokens, live,
            1, min(tokens, logical), capturing, experts, tokens, k, score, execution, status,
            16, triton.next_power_of_2(tokens*k), num_warps=4)
        flat = ids.reshape(-1)
        active = torch.arange(tokens).repeat_interleave(k) < logical
        expected_counts = torch.zeros(experts, dtype=torch.int32).scatter_add_(0, flat, active.int())
        assert torch.equal(counts[1], expected_counts)
        assert counts[0].tolist() == [13]*experts
        assert ntokens.tolist() == [13, logical if capturing else tokens]
        if execution:
            expected = torch.zeros(experts, dtype=torch.int32).scatter_add_(0, flat, torch.ones_like(flat, dtype=torch.int32))
            assert torch.equal(executions[1], expected)
        else:
            assert executions.unique().tolist() == [13]
        if status:
            expected = torch.zeros(experts, dtype=torch.int8).scatter_(0, flat, torch.where(misses, 2, 1).to(torch.int8))
            assert torch.equal(statuses[1], expected)
        else:
            assert statuses.unique().tolist() == [13]
        if score:
            expected = torch.zeros(experts)
            if capturing:
                expected.scatter_add_(0, flat, weights.reshape(-1) * active.float())
            else:
                expected.scatter_add_(0, flat[active], weights.reshape(-1)[active])
            torch.testing.assert_close(scores[1], expected, rtol=5e-6, atol=3e-6, equal_nan=True)
        else:
            assert scores.unique().tolist() == [13.]
