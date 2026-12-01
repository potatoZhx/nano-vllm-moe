from types import SimpleNamespace

import torch
from torch import nn

from scripts.offline_profile_lib import calibrate, detect_moe_config


class _DeepseekStyleGate(nn.Module):
    def __init__(self, hidden_size: int, num_experts: int, top_k: int):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(num_experts, hidden_size))
        self.top_k = top_k

    def forward(self, hidden_states):
        logits = torch.nn.functional.linear(
            hidden_states.reshape(-1, hidden_states.shape[-1]).float(),
            self.weight.float(),
        )
        probs = logits.softmax(dim=-1)
        weights, indices = probs.topk(self.top_k, dim=-1)
        return indices, weights, None


class _Expert(nn.Module):
    def __init__(self, hidden_size: int):
        super().__init__()
        self.proj = nn.Linear(hidden_size, hidden_size, bias=False)

    def forward(self, hidden_states):
        return self.proj(hidden_states)


class _DeepseekStyleMoe(nn.Module):
    def __init__(self, hidden_size: int, num_experts: int, top_k: int):
        super().__init__()
        self.gate = _DeepseekStyleGate(hidden_size, num_experts, top_k)
        self.experts = nn.ModuleList(
            [_Expert(hidden_size) for _ in range(num_experts)]
        )

    def forward(self, hidden_states):
        selected, weights, _ = self.gate(hidden_states)
        flat = hidden_states.reshape(-1, hidden_states.shape[-1])
        output = torch.zeros_like(flat)
        for expert_idx, expert in enumerate(self.experts):
            for route_idx in range(selected.shape[1]):
                mask = selected[:, route_idx].eq(expert_idx)
                if mask.any():
                    output[mask] += (
                        expert(flat[mask]) * weights[mask, route_idx, None]
                    )
        return output.view_as(hidden_states)


class _Layer(nn.Module):
    def __init__(self, hidden_size: int, num_experts: int, top_k: int):
        super().__init__()
        self.mlp = _DeepseekStyleMoe(hidden_size, num_experts, top_k)

    def forward(self, hidden_states):
        return self.mlp(hidden_states)


class _ModelBody(nn.Module):
    def __init__(self, hidden_size: int, num_experts: int, top_k: int):
        super().__init__()
        self.layers = nn.ModuleList(
            [_Layer(hidden_size, num_experts, top_k)]
        )

    def forward(self, hidden_states):
        for layer in self.layers:
            hidden_states = layer(hidden_states)
        return hidden_states


class _Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(
            hidden_size=4,
            n_routed_experts=4,
            num_experts_per_tok=2,
        )
        self.model = _ModelBody(4, 4, 2)

    def forward(self, hidden_states):
        return self.model(hidden_states.float())


def test_deepseek_gate_tuple_is_supported_by_offline_calibration():
    model = _Model().eval()
    moe = detect_moe_config(model)

    calibration = calibrate(
        model,
        moe["moe_attr"],
        [torch.randn(1, 3, 4), torch.randn(1, 2, 4)],
        "cpu",
        moe["num_experts"],
    )

    assert moe == {
        "num_experts": 4,
        "top_k": 2,
        "num_layers": 1,
        "moe_attr": "mlp",
    }
    assert calibration.act_freq.shape == (1, 4)
    assert abs(float(calibration.act_freq.sum()) - 1.0) < 1e-6
    assert calibration.cond_sim.shape == (1, 4, 4)
    assert torch.isfinite(calibration.cond_sim).all()
