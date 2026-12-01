"""Compute-stream copies for deferred expert publication."""
import torch
import triton
import triton.language as tl


@triton.jit
def _copy_expert_pair(gate_dst, down_dst, gate_src, down_src,
                      G: tl.constexpr, D: tl.constexpr, BLOCK: tl.constexpr):
    offset = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    gate = tl.load(gate_src + offset, mask=offset < G, other=0)
    tl.store(gate_dst + offset, gate, mask=offset < G)
    down_offset = offset - G
    down_mask = (down_offset >= 0) & (down_offset < D)
    down = tl.load(down_src + down_offset, mask=down_mask, other=0)
    tl.store(down_dst + down_offset, down, mask=down_mask)


def copy_expert_pair(gate_dst: torch.Tensor, down_dst: torch.Tensor,
                     gate_src: torch.Tensor, down_src: torch.Tensor) -> None:
    """Copy both contiguous weights in one launch; the caller orders LUT writes.

    This replaces only D2D submission. H2D readiness, old readers and consumed
    leases remain the caller's responsibility on the same compute stream.
    """
    g, d = gate_dst.numel(), down_dst.numel()
    _copy_expert_pair[(triton.cdiv(g + d, 4096),)](
        gate_dst, down_dst, gate_src, down_src, g, d, 4096, num_warps=4)
