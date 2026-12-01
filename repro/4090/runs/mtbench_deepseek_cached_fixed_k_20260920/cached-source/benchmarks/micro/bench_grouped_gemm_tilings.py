#!/usr/bin/env python3
"""Micro-benchmark: grouped-GEMM tilings for Qwen3-30B-A3B expert shapes on this GPU.

Times the fused grouped-GEMM kernel for the two expert projections
((N,K)=(1536,2048) gate_up and (2048,768) down) at representative route
counts, comparing:

  fixed  - the built-in measured dispatch (RTX-3080 table by default)
  auto   - Triton autotune (NANOVLLM_GROUPED_GEMM_FIXED_QWEN3=0)
  cand:* - hand-swept candidate tilings for this GPU

Usage:
  python benchmarks/micro/bench_grouped_gemm_tilings.py [--iters 200] [--warmup 50]
"""
from __future__ import annotations

import argparse
import os
import statistics
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch

from nanovllm.layers.fuse_moe.grouped_gemm import (
    _grouped_gemm_forward_kernel,
    fixed_qwen3_moe_config,
    get_num_sms,
    grouped_gemm_forward,
)

SHAPES = [
    ("gate_up", 1536, 2048),
    ("down", 2048, 768),
]
# Route counts seen on the mainline: decode/draft M<=32; verify M in [40..128];
# prefill large.
MS = [8, 16, 24, 32, 48, 72, 96, 104, 128, 256, 512]

CANDIDATES_4090 = [
    # decode-tilt: smaller BLOCK_M for tiny groups; wider N tiles for 128-SM GPUs
    {"BLOCK_SIZE_M": 16, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 64, "num_warps": 4, "num_stages": 4},
    {"BLOCK_SIZE_M": 16, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 32, "num_warps": 4, "num_stages": 4},
    {"BLOCK_SIZE_M": 16, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 64, "num_warps": 4, "num_stages": 3},
    {"BLOCK_SIZE_M": 16, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 32, "num_warps": 4, "num_stages": 5},
    {"BLOCK_SIZE_M": 32, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 64, "num_warps": 4, "num_stages": 4},
    # large-tilt for verify/prefill M
    {"BLOCK_SIZE_M": 32, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 64, "num_warps": 8, "num_stages": 3},
    {"BLOCK_SIZE_M": 64, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 64, "num_warps": 4, "num_stages": 4},
    {"BLOCK_SIZE_M": 64, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 64, "num_warps": 8, "num_stages": 3},
    {"BLOCK_SIZE_M": 64, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 32, "num_warps": 8, "num_stages": 3},
    {"BLOCK_SIZE_M": 128, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 64, "num_warps": 8, "num_stages": 3},
]


def run_fixed_path(x, w, m_sizes, cfg: dict) -> torch.Tensor:
    """Mirror grouped_gemm_forward's fixed-config dispatch."""
    M, K = x.shape
    E, N, _ = w.shape
    y = torch.empty((M, N), device=x.device, dtype=x.dtype)
    NUM_SMS = get_num_sms()
    _grouped_gemm_forward_kernel.fn[(NUM_SMS,)](
        x, w, m_sizes, y,
        M, N, K, E, NUM_SMS,
        x.stride(0), x.stride(1),
        w.stride(0), w.stride(1), w.stride(2),
        y.stride(0), y.stride(1),
        **cfg,
    )
    return y


def make_inputs(M: int, N: int, K: int, num_slots: int, device: torch.device):
    torch.manual_seed(0)
    x = torch.randn(M, K, device=device, dtype=torch.bfloat16)
    w = torch.randn(num_slots, N, K, device=device, dtype=torch.bfloat16)
    # Route distribution over slots mimicking top-8 routing across cached
    # slots: mostly small groups with a few hot experts.
    probs = torch.rand(num_slots)
    probs[torch.randint(0, num_slots, (8,))] *= 4.0
    m_sizes = torch.multinomial(probs, M, replacement=True)
    m_sizes = torch.bincount(m_sizes, minlength=num_slots).to(device=device, dtype=torch.int32)
    return x, w, m_sizes


def time_fn(fn, iters: int, warmup: int) -> float:
    for _ in range(warmup):
        fn()
    times = []
    torch.cuda.synchronize()
    t0 = torch.cuda.Event(enable_timing=True)
    t1 = torch.cuda.Event(enable_timing=True)
    for _ in range(iters):
        t0.record()
        fn()
        t1.record()
        torch.cuda.synchronize()
        times.append(t0.elapsed_time(t1))
    return statistics.median(times)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--iters", type=int, default=200)
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--num-slots", type=int, default=41)
    args = parser.parse_args()

    device = torch.device("cuda")
    print(f"GPU: {torch.cuda.get_device_name(0)}, SMs: {torch.cuda.get_device_properties(0).multi_processor_count}")

    for name, N, K in SHAPES:
        for M in MS:
            x, w, m_sizes = make_inputs(M, N, K, args.num_slots, device)
            fixed = fixed_qwen3_moe_config(M, N, K)
            base = time_fn(lambda: run_fixed_path(x, w, m_sizes, fixed), args.iters, args.warmup)

            os.environ["NANOVLLM_GROUPED_GEMM_FIXED_QWEN3"] = "0"
            try:
                auto = time_fn(lambda: grouped_gemm_forward(x, w, m_sizes), max(50, args.iters // 2), args.warmup)
            finally:
                os.environ.pop("NANOVLLM_GROUPED_GEMM_FIXED_QWEN3", None)

            best_cfg, best_ms = None, base
            for cfg in CANDIDATES_4090:
                try:
                    ms = time_fn(lambda c=cfg: run_fixed_path(x, w, m_sizes, c), args.iters, args.warmup)
                except Exception as exc:
                    continue
                if ms < best_ms:
                    best_cfg, best_ms = cfg, ms
            speedup = base / best_ms if best_ms > 0 else float("nan")
            print(
                f"[{name:7s}] M={M:4d} | fixed(M{fixed['BLOCK_SIZE_M']} N{fixed['BLOCK_SIZE_N']} K{fixed['BLOCK_SIZE_K']} w{fixed['num_warps']} s{fixed['num_stages']}): {base:.4f} ms | "
                f"auto: {auto:.4f} ms | best-cand: {best_ms:.4f} ms"
                + (f" (M{best_cfg['BLOCK_SIZE_M']} N{best_cfg['BLOCK_SIZE_N']} K{best_cfg['BLOCK_SIZE_K']} w{best_cfg['num_warps']} s{best_cfg['num_stages']})" if best_cfg else "")
                + (f"  ==> {speedup:.2f}x" if best_cfg and speedup > 1.03 else "")
            )


if __name__ == "__main__":
    main()
