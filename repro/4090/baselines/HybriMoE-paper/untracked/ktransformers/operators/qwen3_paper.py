"""Qwen3 routing adapter into the repository's existing hybrid expert backend."""
import torch
import torch.nn.functional as F
from transformers.models.qwen3_moe.modeling_qwen3_moe import Qwen3MoeSparseMoeBlock
from .base_operator import BaseInjectedModule
from .experts import KScoreAwareCache

class KQwen3PaperMoE(BaseInjectedModule, Qwen3MoeSparseMoeBlock):
    def forward(self, hidden_states):
        shape = hidden_states.shape
        states = hidden_states.reshape(-1, shape[-1])
        logits = self.gate(states)
        scores = F.softmax(logits, dim=-1, dtype=torch.float32)
        # Keep the author's score-cache update and HSS implementation unchanged.
        layer_idx = self.experts.generate_experts.layer_idx
        KScoreAwareCache._instance.update_priority_scores(layer_idx, scores)
        weights, ids = torch.topk(scores, self.top_k, dim=-1)
        if self.norm_topk_prob:
            weights = weights / weights.sum(dim=-1, keepdim=True)
        output = self.experts(states, ids, weights.to(states.dtype), None)
        return output.reshape(shape), logits
