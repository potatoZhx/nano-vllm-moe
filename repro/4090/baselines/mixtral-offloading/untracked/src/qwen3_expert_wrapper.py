import typing as tp
import torch
from torch import nn
from .utils import nested_flatten, nested_pack


class Qwen3ExpertMLP(nn.Module):
    def __init__(self, hidden_size: int, moe_intermediate_size: int):
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, moe_intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, moe_intermediate_size, bias=False)
        self.down_proj = nn.Linear(moe_intermediate_size, hidden_size, bias=False)
        self.act_fn = nn.SiLU()

    def forward(self, hidden_states):
        return self.down_proj(self.act_fn(self.gate_proj(hidden_states)) * self.up_proj(hidden_states))


class Qwen3ExpertWrapper(nn.Module):
    def __init__(self, expert_module: Qwen3ExpertMLP, device: torch.device):
        super().__init__()
        expert_module, self.storage = self.replace_layer_storage(expert_module, device)
        self.expert_module = expert_module

        self._register_state_dict_hook(self._add_storage_to_state_dict_hook)
        self._register_load_state_dict_pre_hook(self._load_storage_from_state_dict_hook)

    @staticmethod
    def _add_storage_to_state_dict_hook(self, state_dict, prefix, local_metadata):
        state_dict[prefix + 'storage'] = torch.as_tensor(self.storage, dtype=torch.uint8)
        return state_dict

    def _load_storage_from_state_dict_hook(self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs):
        self.storage.copy_(state_dict[prefix + 'storage'].storage().untyped())
        del state_dict[prefix + 'storage']

    def forward(self, *args, **kwargs):
        return self.expert_module(*args, **kwargs)

    @staticmethod
    def replace_layer_storage(layer: Qwen3ExpertMLP, device: torch.device):
        state_dict = {}
        for name in ['gate_proj', 'up_proj', 'down_proj']:
            proj = getattr(layer, name)
            state_dict[name] = {"weight": proj.weight}

        storage_size = 0
        offsets = [0]
        for x in nested_flatten(state_dict):
            if not isinstance(x, torch.Tensor):
                continue
            storage_size += x.nbytes
            offsets.append(storage_size)

        storage = torch.UntypedStorage(storage_size, device=device)

        i = 0
        new_flattened_states = list()
        for x in nested_flatten(state_dict):
            if not isinstance(x, torch.Tensor):
                new_flattened_states.append(x)
                continue
            start = offsets[i]
            end = offsets[i + 1]
            a_view = torch.as_tensor(storage[start:end], dtype=x.dtype, device=device).view(x.shape)
            a_view[...] = x
            assert a_view.data_ptr() == storage.data_ptr() + start
            i += 1
            new_flattened_states.append(a_view)

        state_dict = nested_pack(new_flattened_states, state_dict)

        for name, states in state_dict.items():
            proj = getattr(layer, name)
            proj.weight = nn.Parameter(states["weight"], requires_grad=False)
            setattr(layer, name, proj)

        return layer, storage
