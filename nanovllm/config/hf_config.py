"""Model-family normalization for Hugging Face configs.

The runtime historically consumed Qwen3 names directly.  Keep the engine-side
contract small and explicit so model implementations can expose equivalent
geometry without spreading family-specific fallbacks through the scheduler,
benchmark, and cache allocator.
"""
from __future__ import annotations


def normalize_hf_config(hf_config):
    """Populate the model-agnostic fields consumed by nano-vLLM.

    DeepSeek-V2 calls routed experts ``n_routed_experts`` and reports only its
    rotary sub-dimension as ``head_dim``.  The paged flash-attention cache used
    here stores reconstructed per-head K/V tensors; V is padded to the full Q/K
    width, so its cache width is ``qk_nope_head_dim + qk_rope_head_dim``.
    """
    if getattr(hf_config, "model_type", None) == "deepseek_v2":
        hf_config.num_experts = int(hf_config.n_routed_experts)
        hf_config.num_key_value_heads = int(hf_config.num_attention_heads)
        hf_config.nanovllm_kv_head_dim = int(
            hf_config.qk_nope_head_dim + hf_config.qk_rope_head_dim
        )
        first_moe_layer = int(getattr(hf_config, "first_k_dense_replace", 0))
        moe_layer_freq = int(getattr(hf_config, "moe_layer_freq", 1))
        hf_config.nanovllm_num_moe_layers = sum(
            layer_idx >= first_moe_layer and layer_idx % moe_layer_freq == 0
            for layer_idx in range(int(hf_config.num_hidden_layers))
        )
    elif (
        not hasattr(hf_config, "nanovllm_kv_head_dim")
        and hasattr(hf_config, "head_dim")
    ):
        hf_config.nanovllm_kv_head_dim = int(hf_config.head_dim)
    if not hasattr(hf_config, "nanovllm_num_moe_layers") and hasattr(
        hf_config, "num_hidden_layers"
    ):
        hf_config.nanovllm_num_moe_layers = int(hf_config.num_hidden_layers)
    return hf_config
