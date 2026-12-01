from types import SimpleNamespace
from unittest.mock import patch

import torch
from transformers import DeepseekV2Config

from nanovllm.config.hf_config import normalize_hf_config
from nanovllm.engine.speculative.cost_proxy import VerifyCostProxyMixin
from nanovllm.engine.llm_engine import encode_prompt_for_model
from nanovllm.models.deepseek_v2 import (
    DeepseekV2ForCausalLM,
    DeepseekV2YarnRotaryEmbedding,
)


def test_normalize_deepseek_v2_runtime_geometry():
    config = SimpleNamespace(
        model_type="deepseek_v2",
        n_routed_experts=64,
        num_attention_heads=16,
        qk_nope_head_dim=128,
        qk_rope_head_dim=64,
        num_hidden_layers=27,
        first_k_dense_replace=1,
        moe_layer_freq=1,
    )

    assert normalize_hf_config(config) is config
    assert config.num_experts == 64
    assert config.num_key_value_heads == 16
    assert config.nanovllm_kv_head_dim == 192
    assert config.nanovllm_num_moe_layers == 26


def test_normalize_minimal_mock_config_remains_backward_compatible():
    config = SimpleNamespace(model_type="test", max_position_embeddings=4096)

    assert normalize_hf_config(config) is config
    assert not hasattr(config, "nanovllm_kv_head_dim")


def test_deepseek_packed_mapping_keeps_mla_projections_separate():
    assert DeepseekV2ForCausalLM.packed_modules_mapping == {
        "gate_proj": ("gate_up_proj", 0),
        "up_proj": ("gate_up_proj", 1),
    }


def test_deepseek_rotary_embedding_preserves_shapes_and_rotates_key_and_query():
    config = SimpleNamespace(
        qk_rope_head_dim=4,
        rope_scaling=None,
        rope_parameters=None,
        rope_theta=10000.0,
        max_position_embeddings=8,
    )
    rotary = DeepseekV2YarnRotaryEmbedding(config)
    query = torch.tensor([[[1.0, 2.0, 3.0, 4.0]]])
    key = torch.tensor([[[5.0, 6.0, 7.0, 8.0]]])

    query_out, key_out = rotary(torch.tensor([1]), query, key)

    assert query_out.shape == query.shape
    assert key_out.shape == key.shape
    assert not torch.equal(query_out, query)
    assert not torch.equal(key_out, key)


def test_deepseek_text_encoding_restores_checkpoint_bos_semantics():
    tokenizer = SimpleNamespace(
        bos_token_id=100000,
        encode=lambda _prompt: [42, 43],
    )
    config = SimpleNamespace(model_type="deepseek_v2", bos_token_id=100000)

    assert encode_prompt_for_model(tokenizer, "prompt", config) == [
        100000,
        42,
        43,
    ]


def test_deepseek_text_encoding_does_not_duplicate_existing_bos():
    tokenizer = SimpleNamespace(
        bos_token_id=100000,
        encode=lambda _prompt: [100000, 42],
    )
    config = SimpleNamespace(model_type="deepseek_v2", bos_token_id=100000)

    assert encode_prompt_for_model(tokenizer, "prompt", config) == [100000, 42]


def test_non_deepseek_text_encoding_is_unchanged():
    tokenizer = SimpleNamespace(
        bos_token_id=1,
        encode=lambda _prompt: [42, 43],
    )
    config = SimpleNamespace(model_type="qwen3_moe", bos_token_id=1)

    assert encode_prompt_for_model(tokenizer, "prompt", config) == [42, 43]


def test_deepseek_physical_cache_layers_map_to_contiguous_moe_rows():
    runner = SimpleNamespace(layer_caches={1: "first", 26: "last"})

    logical = VerifyCostProxyMixin._logical_moe_layer_caches(runner)

    assert logical == {0: "first", 1: "last"}


def test_deepseek_acceptance_features_use_contiguous_moe_layer_rows():
    config = DeepseekV2Config(
        vocab_size=32,
        hidden_size=8,
        intermediate_size=16,
        moe_intermediate_size=4,
        num_hidden_layers=3,
        num_attention_heads=2,
        n_routed_experts=4,
        num_experts_per_tok=2,
        first_k_dense_replace=1,
        moe_layer_freq=1,
        n_shared_experts=1,
        kv_lora_rank=4,
        q_lora_rank=None,
        qk_nope_head_dim=2,
        qk_rope_head_dim=2,
        v_head_dim=2,
        max_position_embeddings=16,
        rope_scaling=None,
        enable_heterogeneous=True,
    )

    with patch("torch.distributed.get_world_size", return_value=1), patch(
        "torch.distributed.get_rank", return_value=0
    ), torch.device("meta"):
        model = DeepseekV2ForCausalLM(config)

    moe_blocks = [
        layer.mlp
        for layer in model.model.layers
        if hasattr(layer.mlp, "draft_feature_layer_idx")
    ]
    assert [block.draft_feature_layer_idx for block in moe_blocks] == [0, 1]
    assert model.set_draft_feature_recorder(object()) == 2
