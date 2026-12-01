"""Small decode histograms in one CUDA kernel, with logical/execution separation."""
import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["layer_idx", "logical_tokens", "capturing"])
def _record_histogram(ids, weights, misses, counts, scores, execution_counts, statuses,
                      token_counts, logical_count_device,
                      layer_idx, logical_tokens, capturing,
                      EXPERTS: tl.constexpr, TOKENS: tl.constexpr, K: tl.constexpr,
                      HAS_SCORE: tl.constexpr, HAS_EXECUTION: tl.constexpr, HAS_STATUS: tl.constexpr,
                      BLOCK_E: tl.constexpr, BLOCK_R: tl.constexpr):
    expert = tl.program_id(0) * BLOCK_E + tl.arange(0, BLOCK_E)
    route = tl.arange(0, BLOCK_R)
    valid = route < TOKENS * K
    selected = tl.load(ids + route, valid, other=-1)
    capture_count = tl.load(logical_count_device)
    logical = tl.where(capturing, capture_count, logical_tokens)
    logical_route = route < logical * K
    matches = (expert[:, None] == selected[None, :]) & valid[None, :]
    logical_matches = matches & logical_route[None, :]
    count = tl.sum(logical_matches.to(tl.int32), 1)
    offset = layer_idx * EXPERTS + expert
    tl.store(counts + offset, count, expert < EXPERTS)
    if HAS_EXECUTION:
        tl.store(execution_counts + offset, tl.sum(matches.to(tl.int32), 1), expert < EXPERTS)
    if HAS_SCORE:
        weight = tl.load(weights + route, valid, other=0).to(tl.float32)
        # Match Torch's capture multiplication mask, including NaN * 0.
        # Runtime flags reuse the eager-compiled kernel during graph capture.
        weight = tl.where(capturing, weight * logical_route.to(tl.float32), weight)
        score_matches = matches & (logical_route[None, :] | capturing)
        score = tl.sum(tl.where(score_matches, weight[None, :], 0.), 1)
        tl.store(scores + offset, score, expert < EXPERTS)
    if HAS_STATUS:
        miss = tl.load(misses + route, valid, other=0)
        # As in the existing scatter path, status is constant per expert within
        # a layer: all routes read the same cache mapping, including padding.
        status = tl.max(tl.where(matches, tl.where(miss[None, :], 2, 1), 0), 1)
        tl.store(statuses + offset, status, expert < EXPERTS)
    if tl.program_id(0) == 0:
        tl.store(token_counts + layer_idx, tl.where(capturing, capture_count, TOKENS))


def record_small_histogram(dev, selected, weights, misses, *, layer, tokens, logical_tokens, experts, top_k):
    """Return False for unsupported layouts/modes so the original path runs.

    Router IDs must be in [0, experts), and miss status must be constant per
    expert, the same routing invariants required by the existing scatter path.
    """
    if (not selected.is_cuda or 'activation_count' not in dev or not 0 < tokens <= 32
            or not 0 < experts <= 256 or not 0 < top_k <= 16
            or selected.ndim != 2 or selected.shape[1] != top_k
            or not selected.is_contiguous() or selected.dtype not in (torch.int32, torch.int64)
            or dev['activation_count'].device != selected.device):
        return False
    has_score = 'score_sum' in dev
    has_status = 'expert_status' in dev and misses is not None
    if has_score and (weights is None or weights.device != selected.device
                      or not weights.is_contiguous() or weights.shape != selected.shape
                      or weights.dtype not in (torch.float16, torch.bfloat16, torch.float32)):
        return False
    if has_status and (misses.device != selected.device or not misses.is_contiguous()
                       or misses.numel() < tokens * top_k or misses.dtype != torch.bool):
        return False
    capturing = torch.cuda.is_current_stream_capturing()
    logical = min(tokens, int(logical_tokens))
    if not capturing and logical <= 0:
        return False
    dummy = dev['activation_count']
    _record_histogram[(triton.cdiv(experts, 16),)](
        selected, weights if has_score else dummy, misses if has_status else dummy,
        dummy, dev.get('score_sum', dummy), dev.get('execution_activation_count', dummy),
        dev.get('expert_status', dummy), dev['token_count'], dev['token_count_capture_value'],
        layer, logical, capturing, experts, tokens, top_k, has_score,
        'execution_activation_count' in dev, has_status, 16,
        triton.next_power_of_2(tokens * top_k), num_warps=4,
    )
    return True
