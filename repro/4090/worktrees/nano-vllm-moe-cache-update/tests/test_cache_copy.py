import pytest
import torch

from nanovllm.expert.cache_copy import copy_expert_pair


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("shape", [(17, 31), (4097, 513), (3145728, 1572864)])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_copy_pair_preserves_all_bits_and_tails(shape, dtype):
    integer = torch.int32 if dtype == torch.float32 else torch.int16
    lo, hi = (-2**31, 2**31-1) if integer == torch.int32 else (-32768, 32767)
    gen = torch.Generator().manual_seed(20260911)
    gate, down = [torch.randint(lo, hi, (n,), dtype=integer, generator=gen).view(dtype).cuda()
                  for n in shape]
    gate_dst, down_dst = torch.empty_like(gate), torch.empty_like(down)
    copy_expert_pair(gate_dst, down_dst, gate, down)
    assert torch.equal(gate_dst.view(integer), gate.view(integer))
    assert torch.equal(down_dst.view(integer), down.view(integer))
