"""Diagnostic-only, full bidirectional LUT consistency check at GEMM boundaries."""
import triton
import triton.language as tl


@triton.jit
def probe_lut_consistency(slot_to_expert, expert_to_slot, cached_mask, counts,
                          SLOTS: tl.constexpr, EXPERTS: tl.constexpr,
                          INDEX: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.arange(0, BLOCK)
    mapped = tl.load(expert_to_slot + i, mask=i < EXPERTS, other=-1)
    cached = tl.load(cached_mask + i, mask=i < EXPERTS, other=0)
    valid_slot = (mapped >= 0) & (mapped < SLOTS)
    reverse_expert = tl.load(slot_to_expert + mapped, mask=(i < EXPERTS) & valid_slot, other=-1)
    bad_expert = (i < EXPERTS) & (
        (cached != valid_slot) | ((mapped != -1) & ~valid_slot) |
        (valid_slot & (reverse_expert != i)))

    expert = tl.load(slot_to_expert + i, mask=i < SLOTS, other=-1)
    valid_expert = (expert >= 0) & (expert < EXPERTS)
    reverse_slot = tl.load(expert_to_slot + expert, mask=(i < SLOTS) & valid_expert, other=-1)
    reverse_cached = tl.load(cached_mask + expert, mask=(i < SLOTS) & valid_expert, other=0)
    bad_slot = (i < SLOTS) & (
        ((expert != -1) & ~valid_expert) |
        (valid_expert & ((reverse_slot != i) | ~reverse_cached)))
    failures = tl.sum(bad_expert.to(tl.int32), 0) + tl.sum(bad_slot.to(tl.int32), 0)
    tl.atomic_add(counts + INDEX * 2, (SLOTS + EXPERTS))
    tl.atomic_add(counts + INDEX * 2 + 1, failures)
