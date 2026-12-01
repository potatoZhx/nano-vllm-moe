"""Small fixed-size cached route layout for single-token draft execution."""

import torch
import triton
import triton.language as tl


@triton.jit
def _small_route_layout_kernel(
    slots_ptr, counts_ptr, order_ptr,
    NUM_ROUTES: tl.constexpr, NUM_SLOTS: tl.constexpr,
    BLOCK_ROUTES: tl.constexpr, BLOCK_SLOTS: tl.constexpr,
):
    routes = tl.arange(0, BLOCK_ROUTES)
    slots = tl.load(slots_ptr + routes, routes < NUM_ROUTES, other=NUM_SLOTS)
    # The route index provides the same stable tie break as torch.argsort.
    keys = slots.to(tl.int32) * BLOCK_ROUTES + routes
    sorted_keys = tl.sort(keys, descending=False)
    order = sorted_keys % BLOCK_ROUTES
    tl.store(order_ptr + routes, order, routes < NUM_ROUTES)
    experts = tl.arange(0, BLOCK_SLOTS)
    counts = tl.sum(((slots[None, :] == experts[:, None]) &
                     (routes[None, :] < NUM_ROUTES)).to(tl.int32), 1)
    tl.store(counts_ptr + experts, counts, experts < NUM_SLOTS)


def small_route_layout(gpu_slots: torch.Tensor, num_slots: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Return per-slot counts and stable route order for valid cached slots."""
    num_routes = gpu_slots.numel()
    counts = torch.empty(num_slots, device=gpu_slots.device, dtype=torch.int32)
    order = torch.empty(num_routes, device=gpu_slots.device, dtype=torch.int64)
    _small_route_layout_kernel[(1,)](
        gpu_slots, counts, order, num_routes, num_slots,
        triton.next_power_of_2(num_routes), triton.next_power_of_2(num_slots),
        num_warps=4,
    )
    return counts, order
