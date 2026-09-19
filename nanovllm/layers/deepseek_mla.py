"""Fused layout preparation for DeepSeek's expanded MLA attention path."""

import torch
import triton
import triton.language as tl


@triton.jit
def _prepare_deepseek_qkv_kernel(
    q_ptr, kv_ptr, k_pe_ptr, positions_ptr, cos_sin_ptr,
    query_ptr, key_ptr, value_ptr,
    Q_STRIDE: tl.constexpr, KV_STRIDE: tl.constexpr,
    K_PE_STRIDE: tl.constexpr, CACHE_STRIDE: tl.constexpr,
    POSITION_STRIDE: tl.constexpr,
    NUM_HEADS: tl.constexpr, NOPE_DIM: tl.constexpr,
    ROPE_DIM: tl.constexpr, VALUE_DIM: tl.constexpr,
    HEAD_DIM: tl.constexpr, BLOCK: tl.constexpr,
):
    token = tl.program_id(0)
    head = tl.program_id(1)
    dim = tl.arange(0, BLOCK)
    valid = dim < HEAD_DIM
    is_rope = (dim >= NOPE_DIM) & valid
    rope_dim = dim - NOPE_DIM
    half = ROPE_DIM // 2
    # DeepSeek's projection stores adjacent real/imaginary coordinates, while
    # flash attention consumes the split-half RoPE result.
    pair = rope_dim % half
    second_half = rope_dim >= half
    coord = 2 * pair + second_half.to(tl.int32)
    other_coord = 2 * pair + (~second_half).to(tl.int32)
    q_base = q_ptr + token * Q_STRIDE + head * HEAD_DIM
    q = tl.load(q_base + NOPE_DIM + coord, mask=is_rope, other=0).to(tl.float32)
    q_other = tl.load(q_base + NOPE_DIM + other_coord, mask=is_rope, other=0).to(tl.float32)
    k_base = k_pe_ptr + token * K_PE_STRIDE
    k = tl.load(k_base + coord, mask=is_rope, other=0).to(tl.float32)
    k_other = tl.load(k_base + other_coord, mask=is_rope, other=0).to(tl.float32)
    position = tl.load(positions_ptr + token * POSITION_STRIDE)
    cache_base = cos_sin_ptr + position * CACHE_STRIDE
    cos = tl.load(cache_base + rope_dim, mask=is_rope, other=0).to(tl.float32)
    sin = tl.load(cache_base + ROPE_DIM + rope_dim, mask=is_rope, other=0).to(tl.float32)
    sign = tl.where(second_half, 1.0, -1.0)
    dtype = q_ptr.dtype.element_ty
    # Match the eager checkpoint path: each multiply rounds to activation dtype
    # before addition. Fusing an FMA or retaining FP32 products changes routing.
    q_cos = (q * cos).to(dtype).to(tl.float32)
    q_sin = (sign * q_other * sin).to(dtype).to(tl.float32)
    k_cos = (k * cos).to(dtype).to(tl.float32)
    k_sin = (sign * k_other * sin).to(dtype).to(tl.float32)
    q_rope = q_cos + q_sin
    k_rope = k_cos + k_sin
    q_nope = tl.load(q_base + dim, mask=dim < NOPE_DIM, other=0).to(tl.float32)
    kv_base = kv_ptr + token * KV_STRIDE + head * (NOPE_DIM + VALUE_DIM)
    k_nope = tl.load(kv_base + dim, mask=dim < NOPE_DIM, other=0).to(tl.float32)
    value = tl.load(kv_base + NOPE_DIM + dim, mask=dim < VALUE_DIM, other=0)
    output_offset = (token * NUM_HEADS + head) * HEAD_DIM + dim
    tl.store(query_ptr + output_offset, tl.where(is_rope, q_rope, q_nope), mask=valid)
    tl.store(key_ptr + output_offset, tl.where(is_rope, k_rope, k_nope), mask=valid)
    tl.store(value_ptr + output_offset, value, mask=valid)


def prepare_deepseek_qkv(
    positions: torch.Tensor,
    q: torch.Tensor,
    kv: torch.Tensor,
    k_pe: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    qk_nope_head_dim: int,
    qk_rope_head_dim: int,
    v_head_dim: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Apply interleaved RoPE, broadcast its key and zero-pad V in one launch.

    Inputs are projection views with contiguous head coordinates; token strides
    may include the latent KV portion preceding ``k_pe``.
    """
    tokens, heads, head_dim = q.shape
    positions = positions.reshape(-1)
    outputs = torch.empty((3, tokens, heads, head_dim), device=q.device, dtype=q.dtype)
    query, key, value = outputs.unbind(0)
    _prepare_deepseek_qkv_kernel[(tokens, heads)](
        q, kv, k_pe, positions, cos_sin_cache, query, key, value,
        q.stride(0), kv.stride(0), k_pe.stride(0), cos_sin_cache.stride(0),
        positions.stride(0),
        heads, qk_nope_head_dim, qk_rope_head_dim, v_head_dim, head_dim,
        triton.next_power_of_2(head_dim), num_warps=4,
        enable_fp_fusion=False,
    )
    return query, key, value
