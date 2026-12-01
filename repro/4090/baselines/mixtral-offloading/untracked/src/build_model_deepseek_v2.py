"""DeepSeek-V2-Lite BF16 adapter using the original LRU expert offloading cache."""
import json
from pathlib import Path

import torch
from torch import nn
from safetensors import safe_open
from transformers import DeepseekV2Config, DeepseekV2ForCausalLM

from .expert_cache import ExpertCache
from .qwen3_expert_wrapper import Qwen3ExpertMLP, Qwen3ExpertWrapper


class DeepseekV2CachedExperts(nn.Module):
    def __init__(self, layer_idx, cache):
        super().__init__()
        self.layer_idx = layer_idx
        self.cache = cache

    def forward(self, hidden_states, top_k_index, top_k_weights):
        output = torch.zeros_like(hidden_states)
        active = top_k_index.flatten().unique().tolist()
        for (_, expert_idx), expert in self.cache.load_experts(
            *((self.layer_idx, idx) for idx in active), unordered=True
        ):
            token_idx, slot_idx = torch.where(top_k_index == expert_idx)
            result = expert(hidden_states[token_idx])
            result = (result * top_k_weights[token_idx, slot_idx, None]).to(output.dtype)
            output.index_add_(0, token_idx, result)
        return output


def build_model_deepseek_v2(device, offload_config, model_path):
    config = DeepseekV2Config.from_pretrained(model_path)
    if config.topk_method != 'greedy' or config.norm_topk_prob:
        raise ValueError('This adapter supports DeepSeek-V2-Lite greedy, unnormalized routing only')
    config._attn_implementation = 'sdpa'
    dtype = torch.bfloat16
    layers = list(range(config.first_k_dense_replace, config.num_hidden_layers))
    offloaded = offload_config.offload_per_layer
    resident = config.n_routed_experts - offloaded
    if not 1 <= resident <= config.n_routed_experts:
        raise ValueError('At least one resident expert per layer is required for LRU eviction')
    if offload_config.main_size < len(layers) * resident or offload_config.offload_size < len(layers) * offloaded:
        raise ValueError('Expert cache is too small for the configured offload_per_layer')
    with torch.device('meta'):
        model = DeepseekV2ForCausalLM(config).to(dtype=dtype)

    def make_module():
        expert = Qwen3ExpertMLP(config.hidden_size, config.moe_intermediate_size).to(device=device, dtype=dtype)
        return Qwen3ExpertWrapper(expert, device=device)

    cache = ExpertCache(make_module, offload_config.main_size, offload_config.offload_size, offload_config.buffer_size)
    for layer_idx in layers:
        model.model.layers[layer_idx].mlp.experts = DeepseekV2CachedExperts(layer_idx, cache)

    root = Path(model_path)
    weight_map = json.loads((root / 'model.safetensors.index.json').read_text())['weight_map']
    # Materialize only dense/shared weights; routed experts go directly into the LRU cache.
    for shard in sorted(set(weight_map.values())):
        with safe_open(root / shard, framework='pt', device='cpu') as handle:
            for key in handle.keys():
                if '.mlp.experts.' in key:
                    continue
                module_path, name = key.rsplit('.', 1)
                module = model.get_submodule(module_path)
                setattr(module, name, nn.Parameter(handle.get_tensor(key).to(device=device, dtype=dtype), requires_grad=False))
    missing = [name for name, param in model.named_parameters() if param.is_meta]
    if missing:
        raise RuntimeError(f'Unloaded dense parameters: {missing}')
    # RoPE buffers are nonpersistent and therefore absent from the checkpoint.
    from transformers.models.deepseek_v2.modeling_deepseek_v2 import DeepseekV2RotaryEmbedding
    model.model.rotary_emb = DeepseekV2RotaryEmbedding(config, device=device)
    missing_buffers = [name for name, value in model.named_buffers() if value.is_meta]
    if missing_buffers:
        raise RuntimeError(f'Uninitialized model buffers: {missing_buffers}')
    from contextlib import ExitStack
    with ExitStack() as stack:
        shards = {name: stack.enter_context(safe_open(root / name, framework='pt', device='cpu')) for name in set(weight_map.values())}
        wrapper = make_module()
        for layer_idx in layers:
            for expert_idx in range(config.n_routed_experts):
                for proj in ['gate_proj', 'up_proj', 'down_proj']:
                    key = f'model.layers.{layer_idx}.mlp.experts.{expert_idx}.{proj}.weight'
                    getattr(wrapper.expert_module, proj).weight.data.copy_(shards[weight_map[key]].get_tensor(key))
                cache.add_expert((layer_idx, expert_idx), wrapper, eviction_group=layer_idx, offload=expert_idx < offloaded)
            print(f'Loaded DeepSeek experts layer {layer_idx}: {resident} resident, {offloaded} offloaded', flush=True)
    model.eval()
    model.generation_config.pad_token_id = config.eos_token_id
    return model
