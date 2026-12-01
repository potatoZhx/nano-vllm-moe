"""Causal confidence for a draft layer's original routing prediction.

Deviation is total variation between normalized original and executed sparse
route distributions. Confidence is one minus mean deviation of strictly earlier
MoE layers of this draft token. The current layer only affects later layers.
Original router top-k IDs must be unique; execution IDs may repeat.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _record_reroute_confidence(
    original_ids, original_weights, executed_ids, executed_weights,
    prefix_sum, prefix_count, statistics,
    LAYER: tl.constexpr, CAPACITY: tl.constexpr, K: tl.constexpr, BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    j = tl.arange(0, BLOCK)
    original = tl.load(original_ids + row * K + j, j < K, other=-1)
    executed = tl.load(executed_ids + row * K + j, j < K, other=-2)
    p = tl.load(original_weights + row * K + j, j < K, other=0).to(tl.float32)
    q = tl.load(executed_weights + row * K + j, j < K, other=0).to(tl.float32)
    p_sum, q_sum = tl.sum(p, 0), tl.sum(q, 0)
    p = p / tl.maximum(p_sum, 1.e-12)
    q = q / tl.maximum(q_sum, 1.e-12)
    matches = (original[:, None] == executed[None, :]) & (j[:, None] < K) & (j[None, :] < K)
    q_at_original = tl.sum(tl.where(matches, q[None, :], 0.0), 1)
    extra_q = tl.where(tl.sum(matches.to(tl.int32), 0) == 0, q, 0.0)
    deviation = 0.5 * (tl.sum(tl.abs(p - q_at_original), 0) + tl.sum(extra_q, 0))
    deviation = tl.where((p_sum <= 0) | (q_sum <= 0), 1.0, deviation)
    deviation = tl.minimum(1.0, tl.maximum(0.0, deviation))
    previous_sum = tl.load(prefix_sum + row)
    previous_count = tl.load(prefix_count + row)
    confidence = tl.where(previous_count > 0,
                          1.0 - previous_sum / tl.maximum(previous_count, 1), 1.0)
    confidence = tl.minimum(1.0, tl.maximum(0.0, confidence))
    offset = (LAYER * CAPACITY + row) * 2
    tl.store(statistics + offset, deviation)
    tl.store(statistics + offset + 1, confidence)
    tl.store(prefix_sum + row, previous_sum + deviation)
    tl.store(prefix_count + row, previous_count + 1)


def record_reroute_confidence(
    original_ids: torch.Tensor,
    original_weights: torch.Tensor,
    executed_ids: torch.Tensor,
    executed_weights: torch.Tensor,
    prefix_sum: torch.Tensor,
    prefix_count: torch.Tensor,
    statistics: torch.Tensor,
    layer_idx: int,
) -> None:
    """Update per-token prefix accumulators and [layer, token, (TV, confidence)]."""
    if original_ids.is_cuda:
        _record_reroute_confidence[(original_ids.shape[0],)](
            original_ids.contiguous(), original_weights.contiguous(),
            executed_ids.contiguous(), executed_weights.contiguous(),
            prefix_sum, prefix_count, statistics,
            layer_idx, statistics.shape[1], original_ids.shape[1],
            triton.next_power_of_2(original_ids.shape[1]), num_warps=2,
        )
        return
    p, q = original_weights.float(), executed_weights.float()
    p_sum, q_sum = p.sum(-1, keepdim=True), q.sum(-1, keepdim=True)
    p, q = p / p_sum.clamp_min(1.e-12), q / q_sum.clamp_min(1.e-12)
    matches = original_ids[:, :, None] == executed_ids[:, None, :]
    q_at_original = (matches * q[:, None, :]).sum(-1)
    extra_q = (q * ~matches.any(dim=1)).sum(-1)
    deviation = 0.5 * ((p - q_at_original).abs().sum(-1) + extra_q)
    deviation = torch.where((p_sum[:, 0] <= 0) | (q_sum[:, 0] <= 0), 1.0, deviation).clamp(0, 1)
    rows = original_ids.shape[0]
    prior_sum, prior_count = prefix_sum[:rows], prefix_count[:rows]
    confidence = torch.where(prior_count > 0, 1 - prior_sum / prior_count.clamp_min(1), 1.0).clamp(0, 1)
    statistics[layer_idx, :rows, 0].copy_(deviation)
    statistics[layer_idx, :rows, 1].copy_(confidence)
    prior_sum.add_(deviation)
    prior_count.add_(1)
