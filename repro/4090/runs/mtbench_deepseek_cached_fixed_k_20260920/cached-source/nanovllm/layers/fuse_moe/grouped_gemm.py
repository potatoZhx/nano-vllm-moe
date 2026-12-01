import os

import torch
import triton
import triton.language as tl

from .autotuning import (
    get_autotune_configs,
    get_autotune_keys,
    get_num_sms,
    prune_configs,
)


@triton.autotune(
    configs=get_autotune_configs(),
    prune_configs_by={"early_config_prune": prune_configs},
    key=get_autotune_keys(),
)
@triton.jit
def _grouped_gemm_forward_kernel(
    # Pointers
    x_ptr,
    w_ptr,
    m_sizes_ptr,
    y_ptr,
    # Dimensions
    M: int,
    N: tl.constexpr,
    K: tl.constexpr,
    NUM_EXPERTS: tl.constexpr,
    NUM_SMS: tl.constexpr,
    # Strides
    stride_xm: tl.constexpr,
    stride_xk: tl.constexpr,
    stride_we: tl.constexpr,
    stride_wn: tl.constexpr,
    stride_wk: tl.constexpr,
    stride_ym: tl.constexpr,
    stride_yn: tl.constexpr,
    # Metadata
    BLOCK_SIZE_M: tl.constexpr = 64,
    BLOCK_SIZE_N: tl.constexpr = 64,
    BLOCK_SIZE_K: tl.constexpr = 64,
) -> None:
    tidx = tl.program_id(0)
    m_end = 0
    processed_tiles = 0
    for expert_idx in range(NUM_EXPERTS):
        m_start = m_end
        m_size = tl.load(m_sizes_ptr + expert_idx).to(tl.int32)
        m_end = m_start + m_size
        if m_size > 0:
            # tiles for this group's GEMM
            num_m_tiles = tl.cdiv(m_size, BLOCK_SIZE_M)
            num_n_tiles = tl.cdiv(N, BLOCK_SIZE_N)
            num_tiles_per_expert = num_m_tiles * num_n_tiles

            # Lower bound and upper bound are defined relative to the total tiles processed so far
            # This ensures that we are only processing tiles for the current expert group AND
            # we never exceed the total number of tiles for all expert groups
            while tidx >= processed_tiles and tidx < processed_tiles + num_tiles_per_expert:
                tile_idx = tidx - processed_tiles

                # Output tile for this thread block for this expert group
                # TODO: Check if L2 cache re-use for this order is optimal
                tile_m_idx = tile_idx % num_m_tiles
                tile_n_idx = tile_idx // num_m_tiles

                offs_k = tl.arange(0, BLOCK_SIZE_K)

                offs_m = m_start + tile_m_idx * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
                x_ptrs = x_ptr + stride_xm * offs_m[:, None] + stride_xk * offs_k[None, :]
                mask_m = offs_m < m_end

                offs_n = tile_n_idx * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
                w_ptrs = w_ptr + stride_we * expert_idx + stride_wn * offs_n[:, None] + stride_wk * offs_k[None, :]
                mask_n = offs_n < N

                accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
                # GEMM main loop
                for _ in range(tl.cdiv(K, BLOCK_SIZE_K)):
                    mask_k = offs_k < K
                    x = tl.load(x_ptrs, mask=mask_m[:, None] & mask_k[None, :])
                    w = tl.load(w_ptrs, mask=mask_n[:, None] & mask_k[None, :])

                    accumulator += tl.dot(x, w.T)

                    offs_k += BLOCK_SIZE_K
                    x_ptrs += stride_xk * BLOCK_SIZE_K
                    w_ptrs += stride_wk * BLOCK_SIZE_K
                y = accumulator.to(y_ptr.dtype.element_ty)

                y_ptrs = y_ptr + stride_ym * offs_m[:, None] + stride_yn * offs_n[None, :]
                tl.store(y_ptrs, y, mask=mask_m[:, None] & mask_n[None, :])

                # Move to the next tile within this expert group
                tidx += NUM_SMS

            # Update the total tiles count for the next expert group
            processed_tiles += num_tiles_per_expert


def is_int_tensor(x: torch.Tensor) -> bool:
    return x.dtype in {
        torch.uint8,
        torch.int8,
        torch.int16,
        torch.int32,
        torch.int64,
    }


@triton.jit
def _route_gemm_forward_kernel(
    x_ptr, w_ptr, m_sizes_ptr, y_ptr,
    N: tl.constexpr, K: tl.constexpr, NUM_EXPERTS: tl.constexpr,
    BLOCK_EXPERTS: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr, BLOCK_SIZE_K: tl.constexpr,
):
    """Address each small route directly instead of scanning every slot."""
    route = tl.program_id(0)
    tile_n = tl.program_id(1)
    experts = tl.arange(0, BLOCK_EXPERTS)
    counts = tl.load(m_sizes_ptr + experts, experts < NUM_EXPERTS, other=0)
    ends = tl.cumsum(counts, 0)
    expert = tl.sum(((route >= ends) & (experts < NUM_EXPERTS)).to(tl.int32), 0)
    start = tl.sum(tl.where(experts == expert, ends - counts, 0), 0)
    size = tl.sum(tl.where(experts == expert, counts, 0), 0)
    # A reroute may send several routes to one cached expert. Its first route
    # owns the whole group, preserving weight reuse and the original dot order.
    if (expert < NUM_EXPERTS) & (route == start):
        rows = tl.arange(0, 16)
        cols = tile_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
        ks = tl.arange(0, BLOCK_SIZE_K)
        accumulator = tl.zeros((16, BLOCK_SIZE_N), dtype=tl.float32)
        for block in range(tl.cdiv(K, BLOCK_SIZE_K)):
            offs_k = block * BLOCK_SIZE_K + ks
            x = tl.load(x_ptr + (start + rows[:, None]) * K + offs_k[None, :],
                        (rows[:, None] < size) & (offs_k[None, :] < K), other=0)
            w = tl.load(w_ptr + expert * N * K + cols[:, None] * K + offs_k[None, :],
                        (cols[:, None] < N) & (offs_k[None, :] < K), other=0)
            accumulator += tl.dot(x, w.T)
        tl.store(y_ptr + (start + rows[:, None]) * N + cols[None, :], accumulator,
                 (rows[:, None] < size) & (cols[None, :] < N))
    elif expert >= NUM_EXPERTS:
        # Graph buffers can include inactive trailing routes. Such rows have
        # no expert and must never address the weight bank beyond its end.
        cols = tile_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
        tl.store(y_ptr + route * N + cols, 0, cols < N)


def route_gemm_forward(
    x: torch.Tensor, w: torch.Tensor, m_sizes: torch.Tensor,
    config: dict[str, int] | None = None,
) -> torch.Tensor:
    """Small-route equivalent of grouped GEMM, retaining BF16 dot arithmetic."""
    M, K = x.shape
    assert 0 < M <= 16
    E, N, _ = w.shape
    if config is None:
        config = fixed_deepseek_v2_moe_config(M, N, K)
    config = dict(config)
    config.pop("BLOCK_SIZE_M", None)
    y = torch.empty((M, N), device=x.device, dtype=x.dtype)
    _route_gemm_forward_kernel[(M, triton.cdiv(N, config["BLOCK_SIZE_N"]))](
        x, w, m_sizes, y, N, K, E, triton.next_power_of_2(E), **config,
    )
    return y


def fixed_qwen3_moe_config(M: int, N: int, K: int) -> dict[str, int]:
    """Return measured RTX-3080 configs for Qwen3-30B-A3B expert GEMMs.

    The generic autotuner intentionally excludes M from its cache key.  A
    large synthetic prefill therefore used to select the config later replayed
    for M<=16 decode GEMMs.  These two Qwen expert projections have stable
    shapes, so dispatch the independently measured large/decode optima without
    running Triton's 256-MiB cache-flush benchmark inside a full model.
    """
    if (int(N), int(K)) == (1536, 2048):
        if int(M) <= 32:
            return {
                "BLOCK_SIZE_M": 16,
                "BLOCK_SIZE_N": 64,
                "BLOCK_SIZE_K": 64,
                "num_warps": 4,
                "num_stages": 4,
            }
        return {
            "BLOCK_SIZE_M": 64,
            "BLOCK_SIZE_N": 64,
            "BLOCK_SIZE_K": 64,
            "num_warps": 4,
            "num_stages": 5,
        }
    if (int(N), int(K)) == (2048, 768):
        if int(M) <= 32:
            return {
                "BLOCK_SIZE_M": 16,
                "BLOCK_SIZE_N": 128,
                "BLOCK_SIZE_K": 64,
                "num_warps": 4,
                "num_stages": 3,
            }
        return {
            "BLOCK_SIZE_M": 32,
            "BLOCK_SIZE_N": 128,
            "BLOCK_SIZE_K": 64,
            "num_warps": 8,
            "num_stages": 4,
        }
    raise ValueError(
        "fixed Qwen3 MoE grouped GEMM only supports "
        f"(N,K)=(1536,2048)/(2048,768), got ({int(N)},{int(K)})"
    )


def fixed_deepseek_v2_moe_config(M: int, N: int, K: int) -> dict[str, int]:
    """Return measured RTX-4090 decode tilings for DeepSeek-V2-Lite experts."""
    if (int(N), int(K)) == (2816, 2048):
        return {
            "BLOCK_SIZE_M": 16,
            "BLOCK_SIZE_N": 64 if int(M) <= 16 else 128,
            "BLOCK_SIZE_K": 128,
            "num_warps": 4,
            "num_stages": 3,
        }
    if (int(N), int(K)) == (2048, 1408):
        return {
            "BLOCK_SIZE_M": 16,
            "BLOCK_SIZE_N": 128 if int(M) <= 16 else 64,
            "BLOCK_SIZE_K": 64 if int(M) <= 16 else 128,
            "num_warps": 4,
            "num_stages": 3,
        }
    raise ValueError(
        "fixed DeepSeek-V2 MoE grouped GEMM only supports "
        f"(N,K)=(2816,2048)/(2048,1408), got ({int(N)},{int(K)})"
    )


def _maybe_fixed_qwen3_moe_config(M: int, N: int, K: int) -> dict[str, int] | None:
    """Use decode-aware Qwen3 tilings unless explicitly disabled.

    Unset or any value other than ``0`` enables the measured dispatch for the
    two Qwen3 expert shapes.  Other ``(N,K)`` pairs fall back to autotune so
    non-Qwen3 models keep working when this is the process default.
    """
    if os.getenv("NANOVLLM_GROUPED_GEMM_FIXED_QWEN3", "1") == "0":
        return None
    try:
        return fixed_qwen3_moe_config(M, N, K)
    except ValueError:
        try:
            return fixed_deepseek_v2_moe_config(M, N, K)
        except ValueError:
            return None


def grouped_gemm_forward(
    x: torch.Tensor, w: torch.Tensor, m_sizes: torch.Tensor, dtype: torch.dtype | None = None
) -> torch.Tensor:
    assert x.is_cuda
    assert w.device == x.device
    assert m_sizes.device == x.device
    assert is_int_tensor(m_sizes)
    assert x.is_contiguous()
    assert w.is_contiguous()
    assert m_sizes.is_contiguous()
    assert x.ndim == 2
    assert w.ndim == 3
    assert m_sizes.ndim == 1
    M, K = x.shape
    E, N, _ = w.shape
    assert w.shape[2] == K
    assert m_sizes.numel() == E

    if dtype is None:
        dtype = x.dtype
    if (
        0 < M <= 6
        and (N, K) in {(2816, 2048), (2048, 1408)}
        and dtype == x.dtype
        and x.dtype in {torch.float16, torch.bfloat16}
        and os.getenv("NANOVLLM_DEEPSEEK_ROUTE_GEMM", "1") == "1"
    ):
        return route_gemm_forward(x, w, m_sizes)
    y = torch.empty((M, N), device=x.device, dtype=dtype)
    NUM_SMS = get_num_sms()
    grid = lambda META: (NUM_SMS,)
    fixed_config = _maybe_fixed_qwen3_moe_config(M, N, K)
    kernel = (
        _grouped_gemm_forward_kernel
        if fixed_config is None
        else _grouped_gemm_forward_kernel.fn
    )
    kernel[grid](
        # Pointers
        x,
        w,
        m_sizes,
        y,
        # Dimensions
        M,
        N,
        K,
        E,
        NUM_SMS,
        # Strides
        x.stride(0),
        x.stride(1),
        w.stride(0),
        w.stride(1),
        w.stride(2),
        y.stride(0),
        y.stride(1),
        **({} if fixed_config is None else fixed_config),
    )
    return y
