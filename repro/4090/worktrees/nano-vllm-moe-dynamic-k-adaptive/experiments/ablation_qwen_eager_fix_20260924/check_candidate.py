"""Synthetic fixed-input probe, not an ablation timing request."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import torch
from experiments.ablation_qwen_eager_fix_20260924.candidate import cached_gpu
from nanovllm.layers.fuse_moe.functional import fused_moe_linear


with torch.inference_mode():
    torch.manual_seed(143)
    gate = torch.randn(42, 1536, 2048, device='cuda', dtype=torch.bfloat16)*0.02
    down = torch.randn(42, 2048, 768, device='cuda', dtype=torch.bfloat16)*0.02
    for n in (1, 5):
        h = torch.randn(n, 2048, device='cuda', dtype=torch.bfloat16)
        slots = torch.randint(42, (n*8,), device='cuda')
        indices = torch.argsort(slots, stable=True)
        counts = torch.zeros(42, device='cuda', dtype=torch.int32).scatter_add_(
            0, slots, torch.ones_like(slots, dtype=torch.int32))
        weights = torch.rand(n*8, device='cuda', dtype=torch.bfloat16)/8
        weights[::2] = 0
        p = fused_moe_linear(h[indices//8], gate, counts)
        a,b = p.chunk(2, dim=-1)
        v = fused_moe_linear(torch.nn.functional.silu(a)*b, down, counts)
        v.mul_(weights[indices,None])
        ref = torch.zeros(n*8,2048,device='cuda',dtype=torch.bfloat16)
        ref.index_copy_(0,indices,v)
        ref = ref.reshape(n,8,2048).sum(dim=1)
        actual = cached_gpu(h,indices,weights,counts,gate,down,8)
        torch.testing.assert_close(actual,ref,rtol=.025,atol=.025)
        print(n,'passed',float((actual-ref).abs().max()),flush=True)
