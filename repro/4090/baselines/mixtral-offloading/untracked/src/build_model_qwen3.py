import os
import json
from dataclasses import dataclass
import typing as tp

import torch
from torch import nn
from transformers import AutoConfig, AutoModelForCausalLM
from safetensors.torch import load_file
from tqdm.auto import trange

from .expert_cache import ExpertCache
from .qwen3_expert_wrapper import Qwen3ExpertWrapper, Qwen3ExpertMLP
from .custom_layers import SparseMoeWrapper


@dataclass(frozen=True)
class OffloadConfig:
    main_size: int
    offload_size: int
    buffer_size: int
    offload_per_layer: int


def build_model_qwen3(
    device: torch.device,
    offload_config: OffloadConfig,
    model_path: str,
):
    config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
    hidden_size = config.hidden_size
    moe_intermediate_size = config.moe_intermediate_size
    num_experts = config.num_experts
    num_layers = config.num_hidden_layers

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.float16,
        trust_remote_code=True,
        device_map={"model.embed_tokens": device, "model.norm": device, "lm_head": device},
    )

    for i, layer in enumerate(model.model.layers):
        for name in ['self_attn', 'input_layernorm', 'post_attention_layernorm']:
            getattr(layer, name).to(device)
        layer.mlp.gate.to(device)

    def _make_module():
        expert = Qwen3ExpertMLP(hidden_size, moe_intermediate_size).to(dtype=torch.float16, device=device)
        return Qwen3ExpertWrapper(expert, device=device)

    expert_cache = ExpertCache(
        make_module=_make_module,
        main_size=offload_config.main_size,
        offload_size=offload_config.offload_size,
        buffer_size=offload_config.buffer_size,
    )

    index_path = os.path.join(model_path, "model.safetensors.index.json")
    with open(index_path) as f:
        weight_map = json.load(f)["weight_map"]

    shard_to_layers = {}
    for layer_idx in range(num_layers):
        for expert_idx in range(num_experts):
            key = f"model.layers.{layer_idx}.mlp.experts.{expert_idx}.gate_proj.weight"
            if key in weight_map:
                sf = weight_map[key]
                if sf not in shard_to_layers:
                    shard_to_layers[sf] = []
                shard_to_layers[sf].append(layer_idx)

    gates = {}
    for layer_idx in range(num_layers):
        curr_layer = model.model.layers[layer_idx]
        gates[layer_idx] = curr_layer.mlp.gate.to(device)

    expert_weights = {}
    loaded_layers = set()

    shard_files = sorted(set(weight_map[k] for k in weight_map if "mlp.experts" in k))
    for sf_idx, shard_file in enumerate(shard_files):
        print(f"Loading shard {sf_idx+1}/{len(shard_files)}: {shard_file}")
        shard_data = load_file(os.path.join(model_path, shard_file), device="cpu")

        for key in list(shard_data.keys()):
            if "mlp.experts" not in key:
                del shard_data[key]
                continue
            parts = key.split(".")
            li = int(parts[2])
            ei = int(parts[5])
            proj = parts[6]
            uid = (li, ei)
            if uid not in expert_weights:
                expert_weights[uid] = {}
            expert_weights[uid][proj] = shard_data[key]

        del shard_data

        ready_uids = [uid for uid, w in expert_weights.items() if len(w) == 3]
        for uid in ready_uids:
            layer_idx, expert_idx = uid
            if layer_idx not in loaded_layers:
                model.model.layers[layer_idx].mlp = SparseMoeWrapper(
                    config, layer_idx, gates[layer_idx], expert_cache,
                )
                loaded_layers.add(layer_idx)

            do_offload = expert_idx < offload_config.offload_per_layer
            expert = Qwen3ExpertMLP(hidden_size, moe_intermediate_size).half().to(device)
            w = expert_weights[uid]
            for proj_name in ['gate_proj', 'up_proj', 'down_proj']:
                getattr(expert, proj_name).weight = nn.Parameter(
                    w[proj_name].to(dtype=torch.float16, device=device),
                    requires_grad=False,
                )

            wrapper = Qwen3ExpertWrapper(expert, device=device)
            expert_cache.add_expert(
                uid=uid,
                module=wrapper,
                eviction_group=layer_idx,
                offload=do_offload,
            )
            del wrapper, expert, expert_weights[uid]

        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()
        print(f"  Loaded {len(ready_uids)} experts, {len(expert_weights)} pending")

    return model
