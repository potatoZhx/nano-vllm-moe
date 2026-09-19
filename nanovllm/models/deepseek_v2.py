from __future__ import annotations

import math
import os

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn
from transformers import DeepseekV2Config

from nanovllm.layers.attention import Attention
from nanovllm.layers.deepseek_mla import prepare_deepseek_qkv
from nanovllm.layers.embed_head import ParallelLMHead, VocabParallelEmbedding
from nanovllm.layers.layernorm import RMSNorm
from nanovllm.layers.linear import ColumnParallelLinear, ReplicatedLinear, RowParallelLinear
from nanovllm.models.qwen3_moe import (
    Qwen3MoeDecoderLayer,
    Qwen3MoeForCausalLM,
    Qwen3MoeFusedSparseMoeBlock,
    Qwen3MoeHeterogeneousSparseMoeBlock,
    Qwen3MoeMLP,
    Qwen3MoeModel,
)


def _yarn_get_mscale(scale: float = 1.0, mscale: float = 1.0) -> float:
    if scale <= 1.0:
        return 1.0
    return 0.1 * float(mscale) * math.log(float(scale)) + 1.0


def _yarn_find_correction_dim(
    num_rotations: float,
    dim: int,
    base: float,
    max_position_embeddings: int,
) -> float:
    return (
        dim
        * math.log(max_position_embeddings / (num_rotations * 2.0 * math.pi))
        / (2.0 * math.log(base))
    )


class DeepseekV2YarnRotaryEmbedding(nn.Module):
    """Checkpoint-compatible DeepSeek-V2 YaRN rotary embedding.

    DeepSeek stores the rotary coordinates interleaved in the projection, then
    permutes them to split-half layout before applying RoPE.  Qwen's rotary
    module therefore cannot be reused directly even though both use RoPE.
    """

    def __init__(self, config: DeepseekV2Config) -> None:
        super().__init__()
        dim = int(config.qk_rope_head_dim)
        rope_scaling = getattr(config, "rope_scaling", None)
        if not isinstance(rope_scaling, dict):
            rope_scaling = getattr(config, "rope_parameters", None)
        rope_scaling = dict(rope_scaling or {})
        rope_type = str(rope_scaling.get("type", rope_scaling.get("rope_type", "default")))
        base = getattr(config, "rope_theta", None)
        if base is None:
            base = rope_scaling.get("rope_theta", 10000.0)
        base = float(base)
        max_position = int(config.max_position_embeddings)

        freq_extra = 1.0 / (
            base
            ** (
                torch.arange(0, dim, 2, dtype=torch.float32) / float(dim)
            )
        )
        attention_scale = 1.0
        if rope_type == "yarn":
            factor = float(rope_scaling.get("factor", 1.0))
            original_max_position = int(
                rope_scaling.get("original_max_position_embeddings", max_position)
            )
            beta_fast = float(rope_scaling.get("beta_fast", 32.0))
            beta_slow = float(rope_scaling.get("beta_slow", 1.0))
            low = math.floor(
                _yarn_find_correction_dim(
                    beta_fast, dim, base, original_max_position
                )
            )
            high = math.ceil(
                _yarn_find_correction_dim(
                    beta_slow, dim, base, original_max_position
                )
            )
            low = max(low, 0)
            high = min(high, dim - 1)
            if low == high:
                high += 0.001
            ramp = torch.clamp(
                (torch.arange(dim // 2, dtype=torch.float32) - low)
                / (high - low),
                0.0,
                1.0,
            )
            extrapolation_mask = 1.0 - ramp
            freq_inter = freq_extra / factor
            inv_freq = (
                freq_inter * (1.0 - extrapolation_mask)
                + freq_extra * extrapolation_mask
            )
            attention_scale = _yarn_get_mscale(
                factor, float(rope_scaling.get("mscale", 1.0))
            ) / _yarn_get_mscale(
                factor, float(rope_scaling.get("mscale_all_dim", 0.0))
            )
        elif rope_type in {"default", "none"}:
            inv_freq = freq_extra
        else:
            raise ValueError(f"unsupported DeepSeek-V2 rope type: {rope_type}")

        positions = torch.arange(max_position, dtype=torch.float32)
        freqs = torch.outer(positions, inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        cache = torch.cat(
            (emb.cos() * attention_scale, emb.sin() * attention_scale), dim=-1
        ).to(dtype=torch.get_default_dtype())
        self.register_buffer("cos_sin_cache", cache, persistent=False)

    @staticmethod
    def _rotate_half(x: torch.Tensor) -> torch.Tensor:
        x1, x2 = x.chunk(2, dim=-1)
        return torch.cat((-x2, x1), dim=-1)

    @staticmethod
    def _to_split_half_layout(x: torch.Tensor) -> torch.Tensor:
        dim = x.shape[-1]
        return x.view(*x.shape[:-1], dim // 2, 2).transpose(-1, -2).reshape_as(x)

    def forward(
        self,
        positions: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        cos_sin = self.cos_sin_cache.index_select(0, positions.reshape(-1))
        cos, sin = cos_sin.chunk(2, dim=-1)
        cos = cos.unsqueeze(1)
        sin = sin.unsqueeze(1)
        query = self._to_split_half_layout(query)
        key = self._to_split_half_layout(key)
        query = query * cos + self._rotate_half(query) * sin
        key = key * cos + self._rotate_half(key) * sin
        return query, key


class DeepseekV2RouterLinear(RowParallelLinear):
    """DeepSeek's router evaluates both activations and weights in FP32."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.linear(
            x.float(),
            self.weight.float(),
            self.bias.float() if self.bias is not None and self.tp_rank == 0 else None,
        )
        if self.tp_size > 1:
            dist.all_reduce(y)
        return y


class DeepseekV2Attention(nn.Module):
    """DeepSeek-V2 MLA projected to the runtime's paged flash-attention KV form."""

    def __init__(
        self,
        config: DeepseekV2Config,
        rotary_emb: DeepseekV2YarnRotaryEmbedding,
    ) -> None:
        super().__init__()
        tp_size = dist.get_world_size()
        self.total_num_heads = int(config.num_attention_heads)
        assert self.total_num_heads % tp_size == 0
        self.num_heads = self.total_num_heads // tp_size
        self.q_lora_rank = getattr(config, "q_lora_rank", None)
        self.kv_lora_rank = int(config.kv_lora_rank)
        self.qk_nope_head_dim = int(config.qk_nope_head_dim)
        self.qk_rope_head_dim = int(config.qk_rope_head_dim)
        self.qk_head_dim = self.qk_nope_head_dim + self.qk_rope_head_dim
        self.v_head_dim = int(config.v_head_dim)
        self.fused_qkv = os.environ.get("NANOVLLM_DEEPSEEK_FUSED_QKV", "1") != "0"

        if self.q_lora_rank is None:
            self.q_proj = ColumnParallelLinear(
                config.hidden_size,
                self.total_num_heads * self.qk_head_dim,
                bias=False,
            )
        else:
            self.q_a_proj = ReplicatedLinear(
                config.hidden_size,
                int(self.q_lora_rank),
                bias=bool(getattr(config, "attention_bias", False)),
            )
            self.q_a_layernorm = RMSNorm(
                int(self.q_lora_rank), eps=config.rms_norm_eps
            )
            self.q_b_proj = ColumnParallelLinear(
                int(self.q_lora_rank),
                self.total_num_heads * self.qk_head_dim,
                bias=False,
            )

        self.kv_a_proj_with_mqa = ReplicatedLinear(
            config.hidden_size,
            self.kv_lora_rank + self.qk_rope_head_dim,
            bias=bool(getattr(config, "attention_bias", False)),
        )
        self.kv_a_layernorm = RMSNorm(
            self.kv_lora_rank, eps=config.rms_norm_eps
        )
        self.kv_b_proj = ColumnParallelLinear(
            self.kv_lora_rank,
            self.total_num_heads * (self.qk_nope_head_dim + self.v_head_dim),
            bias=False,
        )
        self.o_proj = RowParallelLinear(
            self.total_num_heads * self.v_head_dim,
            config.hidden_size,
            bias=bool(getattr(config, "attention_bias", False)),
        )
        self.rotary_emb = rotary_emb

        scale = self.qk_head_dim ** -0.5
        rope_scaling = getattr(config, "rope_scaling", None)
        if not isinstance(rope_scaling, dict):
            rope_scaling = getattr(config, "rope_parameters", None)
        if isinstance(rope_scaling, dict):
            factor = float(rope_scaling.get("factor", 1.0))
            mscale_all_dim = float(rope_scaling.get("mscale_all_dim", 0.0))
            if mscale_all_dim:
                mscale = _yarn_get_mscale(factor, mscale_all_dim)
                scale *= mscale * mscale
        self.attn = Attention(
            self.num_heads,
            self.qk_head_dim,
            scale,
            self.num_heads,
        )

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        if self.q_lora_rank is None:
            q = self.q_proj(hidden_states)
        else:
            q = self.q_b_proj(self.q_a_layernorm(self.q_a_proj(hidden_states)))
        q = q.view(-1, self.num_heads, self.qk_head_dim)
        compressed_kv = self.kv_a_proj_with_mqa(hidden_states)
        compressed_kv, k_pe = compressed_kv.split(
            [self.kv_lora_rank, self.qk_rope_head_dim], dim=-1
        )
        kv = self.kv_b_proj(self.kv_a_layernorm(compressed_kv)).view(
            -1,
            self.num_heads,
            self.qk_nope_head_dim + self.v_head_dim,
        )
        if (
            self.fused_qkv
            and q.is_cuda
            and q.dtype in (torch.float16, torch.bfloat16, torch.float32)
            and q.dtype == self.rotary_emb.cos_sin_cache.dtype
            and self.v_head_dim <= self.qk_head_dim
        ):
            query, key, value = prepare_deepseek_qkv(
                positions, q, kv, k_pe, self.rotary_emb.cos_sin_cache,
                self.qk_nope_head_dim, self.qk_rope_head_dim, self.v_head_dim,
            )
        else:
            q_nope, q_pe = q.split(
                [self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1
            )
            k_nope, value = kv.split(
                [self.qk_nope_head_dim, self.v_head_dim], dim=-1
            )
            q_pe, k_pe = self.rotary_emb(
                positions, q_pe, k_pe.view(-1, 1, self.qk_rope_head_dim),
            )
            k_pe = k_pe.expand(-1, self.num_heads, -1)
            query = torch.cat((q_nope, q_pe), dim=-1)
            key = torch.cat((k_nope, k_pe), dim=-1)
            if self.v_head_dim < self.qk_head_dim:
                value = F.pad(value, (0, self.qk_head_dim - self.v_head_dim))
        output = self.attn(query, key, value)
        output = output[..., : self.v_head_dim]
        return self.o_proj(output.flatten(1, -1))


class _DeepseekV2SharedExpertsMixin:
    routed_scaling_factor: float
    shared_experts: Qwen3MoeMLP | None

    def _add_shared_experts(
        self,
        hidden_states: torch.Tensor,
        routed_output: torch.Tensor,
    ) -> torch.Tensor:
        if self.routed_scaling_factor != 1.0:
            routed_output = routed_output * self.routed_scaling_factor
        if self.shared_experts is not None:
            routed_output = routed_output + self.shared_experts(hidden_states)
        return routed_output


class DeepseekV2FusedSparseMoeBlock(
    _DeepseekV2SharedExpertsMixin, Qwen3MoeFusedSparseMoeBlock
):
    def __init__(self, config: DeepseekV2Config) -> None:
        super().__init__(
            num_experts=config.n_routed_experts,
            hidden_size=config.hidden_size,
            intermediate_size=config.moe_intermediate_size,
            num_experts_per_tok=config.num_experts_per_tok,
            norm_topk_prob=config.norm_topk_prob,
            hidden_act=config.hidden_act,
        )
        self.gate = DeepseekV2RouterLinear(
            config.hidden_size, config.n_routed_experts, bias=False
        )
        self.routed_scaling_factor = (
            1.0
            if bool(config.norm_topk_prob)
            else float(config.routed_scaling_factor)
        )
        shared_size = int(config.moe_intermediate_size) * int(
            getattr(config, "n_shared_experts", 0) or 0
        )
        self.shared_experts = (
            Qwen3MoeMLP(config.hidden_size, shared_size, config.hidden_act)
            if shared_size > 0
            else None
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        routed = super().forward(hidden_states)
        return self._add_shared_experts(hidden_states, routed)


class DeepseekV2HeterogeneousSparseMoeBlock(
    _DeepseekV2SharedExpertsMixin, Qwen3MoeHeterogeneousSparseMoeBlock
):
    def __init__(self, config: DeepseekV2Config, layer_idx: int) -> None:
        super().__init__(
            layer_idx=layer_idx,
            num_experts=config.n_routed_experts,
            hidden_size=config.hidden_size,
            num_experts_per_tok=config.num_experts_per_tok,
            norm_topk_prob=config.norm_topk_prob,
            moe_intermediate_size=config.moe_intermediate_size,
        )
        self.gate = DeepseekV2RouterLinear(
            config.hidden_size, config.n_routed_experts, bias=False
        )
        self.routed_scaling_factor = (
            1.0
            if bool(config.norm_topk_prob)
            else float(config.routed_scaling_factor)
        )
        shared_size = int(config.moe_intermediate_size) * int(
            getattr(config, "n_shared_experts", 0) or 0
        )
        self.shared_experts = (
            Qwen3MoeMLP(config.hidden_size, shared_size, config.hidden_act)
            if shared_size > 0
            else None
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        routed = super().forward(hidden_states)
        return self._add_shared_experts(hidden_states, routed)

    def forward_verify_kt_hybrid(self, hidden_states: torch.Tensor) -> torch.Tensor:
        routed = super().forward_verify_kt_hybrid(hidden_states)
        return self._add_shared_experts(hidden_states, routed)


class DeepseekV2DecoderLayer(Qwen3MoeDecoderLayer):
    def __init__(
        self,
        config: DeepseekV2Config,
        layer_idx: int,
        rotary_emb: DeepseekV2YarnRotaryEmbedding,
    ) -> None:
        nn.Module.__init__(self)
        self.layer_idx = int(layer_idx)
        self.self_attn = DeepseekV2Attention(config, rotary_emb)
        setattr(self.self_attn, "layer_idx", int(layer_idx))
        if int(layer_idx) >= int(config.first_k_dense_replace) and (
            int(layer_idx) % int(getattr(config, "moe_layer_freq", 1)) == 0
        ):
            if getattr(config, "enable_heterogeneous", False):
                self.mlp = DeepseekV2HeterogeneousSparseMoeBlock(config, layer_idx)
            else:
                self.mlp = DeepseekV2FusedSparseMoeBlock(config)
        else:
            self.mlp = Qwen3MoeMLP(
                config.hidden_size, config.intermediate_size, config.hidden_act
            )
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )

    def forward_verify_suffix_gpu_only(
        self,
        hidden_states: torch.Tensor,
        selected_experts: torch.Tensor,
        routing_weights: torch.Tensor,
        residual: torch.Tensor,
    ) -> torch.Tensor:
        output = super().forward_verify_suffix_gpu_only(
            hidden_states,
            selected_experts,
            routing_weights,
            residual,
        )
        mlp = self.mlp
        if isinstance(mlp, DeepseekV2HeterogeneousSparseMoeBlock):
            routed = output - residual
            if mlp.routed_scaling_factor != 1.0:
                routed = routed * mlp.routed_scaling_factor
            output = residual + routed
            if mlp.shared_experts is not None:
                output = output + mlp.shared_experts(hidden_states)
        return output


class DeepseekV2Model(Qwen3MoeModel):
    def __init__(self, config: DeepseekV2Config) -> None:
        nn.Module.__init__(self)
        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size, config.hidden_size
        )
        rotary_emb = DeepseekV2YarnRotaryEmbedding(config)
        self.layers = nn.ModuleList(
            [
                DeepseekV2DecoderLayer(config, layer_idx, rotary_emb)
                for layer_idx in range(config.num_hidden_layers)
            ]
        )
        moe_layer_idx = 0
        for layer in self.layers:
            if isinstance(layer.mlp, DeepseekV2HeterogeneousSparseMoeBlock):
                # Predictor and verify-cost artifacts index only MoE blocks.
                # DeepSeek layer 0 is dense, so map physical 1..26 to 0..25.
                layer.mlp.draft_feature_layer_idx = moe_layer_idx
                moe_layer_idx += 1
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.verify_prefetch_controller = None


class DeepseekV2ForCausalLM(Qwen3MoeForCausalLM):
    packed_modules_mapping = {
        "gate_proj": ("gate_up_proj", 0),
        "up_proj": ("gate_up_proj", 1),
    }

    def __init__(self, config: DeepseekV2Config) -> None:
        nn.Module.__init__(self)
        self.model = DeepseekV2Model(config)
        self.num_experts = int(config.n_routed_experts)
        self.lm_head = ParallelLMHead(config.vocab_size, config.hidden_size)
        if config.tie_word_embeddings:
            self.lm_head.weight.data = self.model.embed_tokens.weight.data
