"""Fixed-shape verify routing without per-op Python dispatch or host reads."""
import torch
import triton
import triton.language as tl


@triton.jit
def _verify_plan_kernel(
    selected_ptr, weights_ptr, cached_ptr, slot_expert_ptr, expert_slot_ptr,
    effective_ptr, miss_ptr, counts_ptr, order_ptr, gpu_weights_ptr, lut_ptr, gpu_mask_ptr,
    NUM_ROUTES: tl.constexpr, NUM_EXPERTS: tl.constexpr, NUM_SLOTS: tl.constexpr,
    BLOCK_ROUTES: tl.constexpr, BLOCK_EXPERTS: tl.constexpr, BLOCK_SLOTS: tl.constexpr,
    COMPACT: tl.constexpr,
):
    slots = tl.arange(0, BLOCK_SLOTS)
    resident = tl.load(slot_expert_ptr + slots, slots < NUM_SLOTS, other=-1)
    populated = (slots < NUM_SLOTS) & (resident >= 0)
    first = tl.min(tl.where(populated, slots, NUM_SLOTS), 0)
    has_resident = first < NUM_SLOTS
    first_expert = tl.load(slot_expert_ptr + tl.minimum(first, NUM_SLOTS - 1))

    experts = tl.arange(0, BLOCK_EXPERTS)
    cached = tl.load(cached_ptr + experts, experts < NUM_EXPERTS, other=0)
    fallback = tl.load(slot_expert_ptr + experts % NUM_SLOTS)
    fallback = tl.where(fallback >= 0, fallback, first_expert)
    fallback = tl.where(has_resident, fallback, experts)
    substitution = tl.where(cached, experts, fallback)
    tl.store(lut_ptr + experts, substitution, experts < NUM_EXPERTS)

    routes = tl.arange(0, BLOCK_ROUTES)
    ids = tl.load(selected_ptr + routes, routes < NUM_ROUTES, other=0)
    hit = tl.load(cached_ptr + ids)
    replacement = tl.load(slot_expert_ptr + ids % NUM_SLOTS)
    replacement = tl.where(replacement >= 0, replacement, first_expert)
    replacement = tl.where(has_resident, replacement, ids)
    effective = tl.where(hit, ids, replacement)
    route_slots = tl.load(expert_slot_ptr + effective)
    sort_slots = tl.where(routes < NUM_ROUTES, route_slots, NUM_SLOTS)
    if COMPACT:
        sort_slots = tl.where(hit, sort_slots, NUM_SLOTS)
    keys = sort_slots.to(tl.int32) * BLOCK_ROUTES + routes
    order = tl.sort(keys, descending=False) % BLOCK_ROUTES
    active = routes < NUM_ROUTES
    if COMPACT:
        active = active & hit
    counts = tl.sum(((route_slots[None, :] == slots[:, None]) & active[None, :]).to(tl.int32), 1)
    weights = tl.load(weights_ptr + routes, routes < NUM_ROUTES, other=0)
    tl.store(effective_ptr + routes, effective, routes < NUM_ROUTES)
    tl.store(miss_ptr + routes, ~hit, routes < NUM_ROUTES)
    tl.store(counts_ptr + slots, counts, slots < NUM_SLOTS)
    tl.store(order_ptr + routes, order, routes < NUM_ROUTES)
    tl.store(gpu_weights_ptr + routes, tl.where(hit, weights, 0), routes < NUM_ROUTES)
    tl.store(gpu_mask_ptr + routes, True, routes < NUM_ROUTES)


def verify_route_tensors(selected, weights, cached, slot_expert, expert_slot, compact=False):
    """Exact counterpart of the reference planner, including pending-slot holes.

    LUTs are read on every invocation/replay: no cached host routing decisions
    and no graph capture are hidden inside this function.
    """
    n, e, s = selected.numel(), cached.numel(), slot_expert.numel()
    effective = torch.empty_like(selected, dtype=torch.int64)
    miss = torch.empty_like(selected, dtype=torch.bool)
    counts = torch.empty(s, device=selected.device, dtype=torch.int32)
    order = torch.empty_like(selected, dtype=torch.int64)
    gpu_weights = torch.empty_like(weights)
    lut = torch.empty(e, device=selected.device, dtype=torch.int64)
    gpu_mask = torch.empty_like(selected, dtype=torch.bool)
    _verify_plan_kernel[(1,)](
        selected, weights, cached, slot_expert, expert_slot,
        effective, miss, counts, order, gpu_weights, lut, gpu_mask,
        n, e, s, triton.next_power_of_2(n), triton.next_power_of_2(e), triton.next_power_of_2(s),
        compact, num_warps=4,
    )
    return effective, miss, counts, order, gpu_weights, lut, gpu_mask
