"""Numerical coverage for fused MLA layout and DeepSeek's RoPE convention."""

from types import SimpleNamespace
from unittest.mock import patch
import copy

import pytest
import torch
import torch.nn.functional as F
from transformers import DeepseekV2Config

from nanovllm.layers.deepseek_mla import prepare_deepseek_qkv
from nanovllm.models.deepseek_v2 import (
    DeepseekV2Attention,
    DeepseekV2YarnRotaryEmbedding,
    _DeepseekV2SharedExpertsMixin,
)
from nanovllm.utils.context import reset_context, set_context


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA and Triton")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("tokens", [0, 1, 7, 257])
@pytest.mark.parametrize("geometry", [(16, 128, 64, 128), (2, 8, 4, 12)])
def test_fused_deepseek_qkv_matches_eager_exactly(dtype, tokens, geometry):
    heads, nope_dim, rope_dim, value_dim = geometry
    torch.manual_seed(41)
    config = SimpleNamespace(
        qk_rope_head_dim=rope_dim,
        rope_scaling={"type": "yarn", "factor": 4.0, "mscale": 0.707,
                      "mscale_all_dim": 0.707},
        rope_theta=10000.0,
        max_position_embeddings=1024,
    )
    rotary = DeepseekV2YarnRotaryEmbedding(config).to(device="cuda", dtype=dtype)
    q = torch.randn(tokens * 2, heads, nope_dim + rope_dim, device="cuda", dtype=dtype)[::2]
    kv = torch.randn(tokens * 2, heads, nope_dim + value_dim, device="cuda", dtype=dtype)[::2]
    # Actual key RoPE is a strided view into the latent KV projection.
    compressed_kv = torch.randn(tokens, 512 + rope_dim, device="cuda", dtype=dtype)
    k_pe = compressed_kv[:, 512:]
    positions = torch.randint(0, 1024, (tokens * 2,), device="cuda")[::2]
    q_nope, q_pe = q.split([nope_dim, rope_dim], dim=-1)
    k_nope, value = kv.split([nope_dim, value_dim], dim=-1)
    query_rope, key_rope = rotary(positions, q_pe, k_pe.view(tokens, 1, rope_dim))
    expected = (
        torch.cat((q_nope, query_rope), dim=-1),
        torch.cat((k_nope, key_rope.expand(-1, heads, -1)), dim=-1),
        F.pad(value, (0, nope_dim + rope_dim - value_dim)),
    )

    actual = prepare_deepseek_qkv(
        positions, q, kv, k_pe, rotary.cos_sin_cache,
        nope_dim, rope_dim, value_dim,
    )

    for result, reference in zip(actual, expected):
        torch.testing.assert_close(result, reference, rtol=0, atol=0)


@pytest.mark.parametrize("scale", [1.0, 2.5])
@pytest.mark.parametrize("with_shared", [False, True])
def test_deepseek_shared_expert_scaling_preserves_nonunit_factor(scale, with_shared):
    block = _DeepseekV2SharedExpertsMixin()
    block.routed_scaling_factor = scale
    block.shared_experts = (lambda x: x * 0.5) if with_shared else None
    hidden = torch.tensor([[1.0, -2.0, 0.125]], dtype=torch.bfloat16)
    routed = torch.tensor([[0.5, 1.5, -0.25]], dtype=torch.bfloat16)
    expected = routed * scale
    if with_shared:
        expected = expected + hidden * 0.5

    result = block._add_shared_experts(hidden, routed)

    torch.testing.assert_close(result, expected, rtol=0, atol=0)
    if scale == 1.0 and not with_shared:
        assert result is routed


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA and Triton")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("q_lora_rank", [None, 8])
@torch.inference_mode()
def test_deepseek_attention_prefill_and_decode_graph_replay_match(dtype, q_lora_rank):
    torch.manual_seed(19)
    config = DeepseekV2Config(
        hidden_size=32, num_attention_heads=16, q_lora_rank=q_lora_rank,
        kv_lora_rank=16, qk_nope_head_dim=128, qk_rope_head_dim=64,
        v_head_dim=128, max_position_embeddings=256,
        rope_scaling={"type": "yarn", "factor": 4.0},
    )
    with patch("torch.distributed.get_world_size", return_value=1), patch(
        "torch.distributed.get_rank", return_value=0
    ):
        eager = DeepseekV2Attention(config, DeepseekV2YarnRotaryEmbedding(config))
    eager = eager.cuda().to(dtype)
    for param in eager.parameters():
        param.uniform_(-0.05, 0.05)
    eager.fused_qkv = False
    fused = copy.deepcopy(eager)
    fused.fused_qkv = True
    for attention in (eager, fused):
        attention.attn.k_cache = torch.zeros((1, 256, 16, 192), device="cuda", dtype=dtype)
        attention.attn.v_cache = torch.zeros_like(attention.attn.k_cache)
    positions = torch.arange(7, device="cuda")
    hidden = torch.randn(7, 32, device="cuda", dtype=dtype)
    cu_seqlens = torch.tensor([0, 7], device="cuda", dtype=torch.int32)
    try:
        set_context(
            True, cu_seqlens_q=cu_seqlens, cu_seqlens_k=cu_seqlens,
            max_seqlen_q=7, max_seqlen_k=7, slot_mapping=positions.int(),
        )
        torch.testing.assert_close(fused(positions, hidden), eager(positions, hidden), rtol=0, atol=0)
        positions = torch.tensor([7], device="cuda")
        hidden = torch.randn(1, 32, device="cuda", dtype=dtype)
        slot_mapping = positions.int()
        context_lens = torch.tensor([8], device="cuda", dtype=torch.int32)
        set_context(
            False, slot_mapping=slot_mapping, context_lens=context_lens,
            block_tables=torch.tensor([[0]], device="cuda", dtype=torch.int32),
        )
        for _ in range(3):
            eager(positions, hidden)
            fused(positions, hidden)
        torch.cuda.synchronize()
        eager_graph, fused_graph = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
        with torch.cuda.graph(eager_graph):
            eager_output = eager(positions, hidden)
        with torch.cuda.graph(fused_graph):
            fused_output = fused(positions, hidden)
        for position in [8, 15, 31]:
            positions.fill_(position)
            slot_mapping.fill_(position)
            context_lens.fill_(position + 1)
            hidden.copy_(torch.randn_like(hidden))
            eager_graph.replay()
            fused_graph.replay()
            torch.testing.assert_close(fused_output, eager_output, rtol=0, atol=0)
            torch.testing.assert_close(fused.attn.k_cache, eager.attn.k_cache, rtol=0, atol=0)
            torch.testing.assert_close(fused.attn.v_cache, eager.attn.v_cache, rtol=0, atol=0)
    finally:
        reset_context()
