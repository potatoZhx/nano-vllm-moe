from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from nanovllm.expert.cpu_weights import ExpertTensor, copy_expert_tensor


class _ImmediateEvent:
    def query(self) -> bool:
        return True

    def synchronize(self) -> None:
        return


@dataclass
class StagingReservation:
    layer_idx: int
    staging_slot_idx: int
    expert_idx: int
    generation: int


@dataclass
class ActiveReservation:
    layer_idx: int
    active_slot_idx: int
    expert_idx: int
    generation: int
    prev_expert: int = -1  # expert evicted to make room; -1 if slot was empty
    segment_safe: bool = False


@dataclass
class _DeferredActiveWrite:
    staging: StagingReservation | None = None
    gate_up: torch.Tensor | None = None
    down: torch.Tensor | None = None
    flat: torch.Tensor | None = None
    ready: object | None = None


@dataclass
class PublishedExpert:
    layer_idx: int
    expert_idx: int
    active_slot_idx: int
    staging_slot_idx: int
    generation: int


@dataclass
class LayerCacheSnapshot:
    layer_idx: int
    cached_expert_mask: torch.Tensor
    expert_to_slot_lut: torch.Tensor
    slot_to_expert_lut: torch.Tensor
    last_access_step: list[int]
    access_count: list[int]
    access_score_sum: list[float]
    slot_generation: list[int]


class LayerExpertCache:
    """Per-layer fixed-slot expert cache stored as contiguous [S, N, K] buffers."""

    def __init__(
        self,
        num_experts: int,
        slots_per_layer: int,
        gate_up_shape: tuple[int, int],
        down_shape: tuple[int, int],
        device: torch.device,
        dtype: torch.dtype,
        cpu_expert_pool: dict[int, dict[str, torch.Tensor]] | None = None,
        staging_slots_per_layer: int = 0,
        enable_prefetch: bool = False,
        fused_lut_updates: bool = False,
        device_lut_scalar_copy: bool = False,
        deferred_weight_copy: str = "torch",
        prefetch_packed_transfer: bool = False,
        gpu_cache_enabled: bool = True,
    ) -> None:
        self.num_experts = num_experts
        if not gpu_cache_enabled and enable_prefetch:
            raise ValueError("a disabled GPU expert cache cannot enable prefetch")
        self.num_slots = max(1, min(slots_per_layer, self.num_experts)) if gpu_cache_enabled else 0
        self.cpu_expert_pool = cpu_expert_pool or {}
        self.enable_prefetch = bool(enable_prefetch)
        self.fused_lut_updates = bool(fused_lut_updates)
        self.device_lut_scalar_copy = bool(device_lut_scalar_copy)
        if deferred_weight_copy not in {"torch", "triton"}:
            raise ValueError("unsupported deferred weight copy backend")
        self.deferred_weight_copy = deferred_weight_copy
        self.prefetch_packed_transfer = bool(prefetch_packed_transfer)
        if self.fused_lut_updates and self.device_lut_scalar_copy:
            raise ValueError(
                "device_lut_scalar_copy and fused_lut_updates are mutually exclusive"
            )
        self.num_staging_slots = int(staging_slots_per_layer) if self.enable_prefetch else 0

        # Buffers are always contiguous and fixed-size for fused MoE kernels.
        self.gate_up_buffer = torch.empty((self.num_slots, gate_up_shape[0], gate_up_shape[1]), device=device, dtype=dtype).contiguous()
        self.down_buffer = torch.empty((self.num_slots, down_shape[0], down_shape[1]), device=device, dtype=dtype).contiguous()

        # Mapping starts empty and is populated by slot-level writes.
        self.slot_to_expert: list[int] = [-1] * self.num_slots
        self.expert_to_slot: dict[int, int] = {}
        self.expert_to_slot_lut = torch.full(
            (self.num_experts,),
            -1,
            dtype=torch.int64,
            device=device,
        )
        self.slot_to_expert_lut = torch.full(
            (self.num_slots,),
            -1,
            dtype=torch.int64,
            device=device,
        )
        self.cached_expert_mask = torch.zeros(
            (self.num_experts,),
            dtype=torch.bool,
            device=device,
        )
        self.cached_expert_mask_host = np.zeros(self.num_experts, dtype=bool)
        if self.device_lut_scalar_copy:
            self._expert_id_values_device = torch.arange(
                self.num_experts, dtype=torch.int64, device=device
            )
            self._slot_id_values_device = torch.arange(
                self.num_slots, dtype=torch.int64, device=device
            )
            self._neg_one_i64_device = torch.full(
                (1,), -1, dtype=torch.int64, device=device
            )
            self._bool_true_device = torch.ones(
                (1,), dtype=torch.bool, device=device
            )
            self._bool_false_device = torch.zeros(
                (1,), dtype=torch.bool, device=device
            )
        else:
            self._expert_id_values_device = None
            self._slot_id_values_device = None
            self._neg_one_i64_device = None
            self._bool_true_device = None
            self._bool_false_device = None

        self.last_access_step = [-1] * self.num_experts
        self.access_count = [0] * self.num_experts
        # Read-only hot-path mirrors for transfer-aware shadow snapshots.
        self.last_access_step_array = np.full(
            self.num_experts, -1, dtype=np.int32
        )
        self.access_count_array = np.zeros(
            self.num_experts, dtype=np.int32
        )
        self.access_score_sum = [0.0] * self.num_experts
        self.slot_generation = [0] * self.num_slots
        self._cache_fill_no_cpu_flag_device: torch.Tensor | None = None
        self._cache_fill_no_cpu_flag_host: torch.Tensor | None = None

        self.staging_packed_buffer = None
        if self.num_staging_slots > 0 and self.prefetch_packed_transfer:
            gate_numel = gate_up_shape[0] * gate_up_shape[1]
            down_numel = down_shape[0] * down_shape[1]
            self.staging_packed_buffer = torch.empty(
                (self.num_staging_slots, gate_numel + down_numel), device=device, dtype=dtype)
            # Each expert view is contiguous. The full [S, ...] views have a
            # larger outer stride; active fused-GEMM buffers remain unchanged.
            self.staging_gate_up_buffer = self.staging_packed_buffer[:, :gate_numel].view(
                self.num_staging_slots, *gate_up_shape)
            self.staging_down_buffer = self.staging_packed_buffer[:, gate_numel:].view(
                self.num_staging_slots, *down_shape)
        elif self.num_staging_slots > 0:
            self.staging_gate_up_buffer = torch.empty(
                (self.num_staging_slots, gate_up_shape[0], gate_up_shape[1]),
                device=device,
                dtype=dtype,
            ).contiguous()
            self.staging_down_buffer = torch.empty(
                (self.num_staging_slots, down_shape[0], down_shape[1]),
                device=device,
                dtype=dtype,
            ).contiguous()
        else:
            self.staging_gate_up_buffer = None
            self.staging_down_buffer = None

        self.staging_slot_state = [0] * self.num_staging_slots
        self.staging_slot_to_expert = [-1] * self.num_staging_slots
        self.staging_slot_generation = [0] * self.num_staging_slots
        self.active_slot_pending_expert = [-1] * self.num_slots
        self._deferred_active_writes: dict[tuple[int, int], _DeferredActiveWrite] = {}
        self._active_unmap_events: dict[tuple[int, int], object] = {}
        self._active_write_events: dict[tuple[int, int], object] = {}
        self._staging_retire_events: dict[int, object] = {}
        self._staging_write_events: dict[int, object] = {}

    def _set_slot_to_expert_lut(self, slot_idx: int, expert_idx: int) -> None:
        if not self.device_lut_scalar_copy:
            self.slot_to_expert_lut[slot_idx] = expert_idx
            return
        source = (
            self._expert_id_values_device.narrow(0, int(expert_idx), 1)
            if expert_idx >= 0
            else self._neg_one_i64_device
        )
        self.slot_to_expert_lut.narrow(0, int(slot_idx), 1).copy_(
            source, non_blocking=True
        )

    def _set_expert_to_slot_lut(self, expert_idx: int, slot_idx: int) -> None:
        if not self.device_lut_scalar_copy:
            self.expert_to_slot_lut[expert_idx] = slot_idx
            return
        source = (
            self._slot_id_values_device.narrow(0, int(slot_idx), 1)
            if slot_idx >= 0
            else self._neg_one_i64_device
        )
        self.expert_to_slot_lut.narrow(0, int(expert_idx), 1).copy_(
            source, non_blocking=True
        )

    def _set_cached_expert_mask(self, expert_idx: int, value: bool) -> None:
        if not self.device_lut_scalar_copy:
            self.cached_expert_mask[expert_idx] = bool(value)
            return
        source = self._bool_true_device if value else self._bool_false_device
        self.cached_expert_mask.narrow(0, int(expert_idx), 1).copy_(
            source, non_blocking=True
        )

    def _unmap_device_slot(self, *, previous_expert: int, slot_idx: int) -> None:
        from nanovllm.expert.cache_lut import unmap_cache_slot

        unmap_cache_slot(
            self.expert_to_slot_lut,
            self.slot_to_expert_lut,
            self.cached_expert_mask,
            previous_expert=int(previous_expert),
            slot_idx=int(slot_idx),
        )

    def _publish_device_slot(
        self,
        *,
        previous_expert: int,
        expert_idx: int,
        slot_idx: int,
        evict_previous: bool,
    ) -> None:
        from nanovllm.expert.cache_lut import commit_cache_slot

        commit_cache_slot(
            self.expert_to_slot_lut,
            self.slot_to_expert_lut,
            self.cached_expert_mask,
            previous_expert=int(previous_expert),
            expert_idx=int(expert_idx),
            slot_idx=int(slot_idx),
            evict_previous=bool(evict_previous),
        )

    def put_to_slot(
        self,
        slot_idx: int,
        expert_idx: int,
        gate_up_cpu: ExpertTensor,
        down_cpu: ExpertTensor,
    ) -> None:
        assert 0 <= slot_idx < self.num_slots
        pending = self.active_slot_pending_expert[slot_idx]
        if pending >= 0:
            key = (slot_idx, self.slot_generation[slot_idx])
            if key in self._deferred_active_writes:
                self.cancel_deferred_active_prefetch(ActiveReservation(
                    -1, slot_idx, pending, key[1], self.slot_to_expert[slot_idx]
                ))
            else:
                # An explicit cache fill supersedes a direct transfer only
                # after that transfer has finished writing this active slot.
                ready = self._active_write_events.pop(key, None)
                if ready is not None and self.gate_up_buffer.is_cuda:
                    torch.cuda.current_stream(self.gate_up_buffer.device).wait_event(ready)
                self._active_unmap_events.pop(key, None)
        prev_expert = self.slot_to_expert[slot_idx]
        if prev_expert >= 0 and prev_expert in self.expert_to_slot:
            del self.expert_to_slot[prev_expert]
            self.expert_to_slot_lut[prev_expert] = -1
            self.cached_expert_mask[prev_expert] = False
            self.cached_expert_mask_host[prev_expert] = False

        copy_expert_tensor(self.gate_up_buffer[slot_idx], gate_up_cpu, non_blocking=True)
        copy_expert_tensor(self.down_buffer[slot_idx], down_cpu, non_blocking=True)
        self.slot_to_expert[slot_idx] = expert_idx
        self.slot_to_expert_lut[slot_idx] = expert_idx
        self.expert_to_slot[expert_idx] = slot_idx
        self.expert_to_slot_lut[expert_idx] = slot_idx
        self.cached_expert_mask[expert_idx] = True
        self.cached_expert_mask_host[expert_idx] = True
        self.active_slot_pending_expert[slot_idx] = -1
        self.slot_generation[slot_idx] += 1

    def mark_access(
        self,
        expert_ids: torch.Tensor,
        routing_weights: torch.Tensor | None,
        step_id: int,
    ) -> None:
        if expert_ids.numel() == 0:
            return
        flat_experts = expert_ids.reshape(-1).to(torch.int64)
        unique_ids, inverse = torch.unique(flat_experts, return_inverse=True)
        score_sum = None
        if routing_weights is not None and routing_weights.numel() == expert_ids.numel():
            flat_weights = routing_weights.reshape(-1).float()
            score_sum = torch.zeros((unique_ids.numel(),), dtype=torch.float32, device=flat_weights.device)
            score_sum.scatter_add_(0, inverse, flat_weights)

        for i, expert_idx in enumerate(unique_ids.tolist()):
            if not (0 <= expert_idx < self.num_experts):
                continue
            self.last_access_step[expert_idx] = int(step_id)
            self.access_count[expert_idx] += 1
            self.last_access_step_array[expert_idx] = int(step_id)
            self.access_count_array[expert_idx] += 1
            if score_sum is not None:
                self.access_score_sum[expert_idx] += float(score_sum[i].item())

    def mark_access_aggregated(
        self,
        expert_ids: torch.Tensor,
        activation_count: torch.Tensor | None,
        score_sum: torch.Tensor | None,
        step_id: int,
    ) -> None:
        if expert_ids.numel() == 0:
            return
        expert_ids_cpu = expert_ids if expert_ids.device.type == "cpu" and expert_ids.dtype == torch.int64 else expert_ids.to(device=torch.device("cpu"), dtype=torch.int64)
        expert_list = expert_ids_cpu.tolist()
        activation_list = (
            (activation_count if activation_count.device.type == "cpu" and activation_count.dtype == torch.int64 else activation_count.to(device=torch.device("cpu"), dtype=torch.int64)).tolist()
            if activation_count is not None
            else None
        )
        score_list = (
            (score_sum if score_sum.device.type == "cpu" and score_sum.dtype == torch.float32 else score_sum.to(device=torch.device("cpu"), dtype=torch.float32)).tolist()
            if score_sum is not None
            else None
        )

        for i, expert_idx in enumerate(expert_list):
            if not (0 <= expert_idx < self.num_experts):
                continue
            self.last_access_step[expert_idx] = int(step_id)
            self.access_count[expert_idx] += int(activation_list[i]) if activation_list is not None else 1
            self.last_access_step_array[expert_idx] = int(step_id)
            self.access_count_array[expert_idx] = self.access_count[
                expert_idx
            ]
            if score_list is not None:
                self.access_score_sum[expert_idx] += float(score_list[i])

    def snapshot(self, layer_idx: int) -> LayerCacheSnapshot:
        return LayerCacheSnapshot(
            layer_idx=layer_idx,
            cached_expert_mask=self.cached_expert_mask.clone(),
            expert_to_slot_lut=self.expert_to_slot_lut.clone(),
            slot_to_expert_lut=self.slot_to_expert_lut.clone(),
            last_access_step=list(self.last_access_step),
            access_count=list(self.access_count),
            access_score_sum=list(self.access_score_sum),
            slot_generation=list(self.slot_generation),
        )

    def reserve_staging_slot(self, expert_idx: int) -> StagingReservation | None:
        if self.num_staging_slots <= 0:
            return None
        for slot_idx in range(self.num_staging_slots):
            retired = self._staging_retire_events.get(slot_idx)
            if retired is not None and retired.query():
                self._staging_retire_events.pop(slot_idx)
                self._staging_write_events.pop(slot_idx, None)
                self.staging_slot_state[slot_idx] = 0
                self.staging_slot_to_expert[slot_idx] = -1
            if self.staging_slot_state[slot_idx] == 0:
                self._staging_write_events.pop(slot_idx, None)
                self.staging_slot_state[slot_idx] = 1
                self.staging_slot_to_expert[slot_idx] = int(expert_idx)
                self.staging_slot_generation[slot_idx] += 1
                return StagingReservation(
                    layer_idx=-1,
                    staging_slot_idx=slot_idx,
                    expert_idx=int(expert_idx),
                    generation=int(self.staging_slot_generation[slot_idx]),
                )
        return None

    def _retire_staging(self, reservation: StagingReservation, event: object) -> None:
        """Keep storage leased until its last DMA/D2D user has completed."""
        idx = reservation.staging_slot_idx
        if self.staging_slot_generation[idx] != reservation.generation:
            return
        self.staging_slot_state[idx] = 3
        self._staging_retire_events[idx] = event

    def cancel_staging_reservation(self, reservation: StagingReservation) -> None:
        idx = reservation.staging_slot_idx
        if not (0 <= idx < self.num_staging_slots):
            return
        if self.staging_slot_generation[idx] != reservation.generation:
            return
        if idx in self._staging_retire_events:
            return
        ready = self._staging_write_events.get(idx)
        if ready is not None and not ready.query():
            self._retire_staging(reservation, ready)
            return
        self.staging_slot_state[idx] = 0
        self.staging_slot_to_expert[idx] = -1

    def begin_async_put_to_staging(
        self,
        reservation: StagingReservation,
        gate_up_cpu: ExpertTensor,
        down_cpu: ExpertTensor,
        stream: torch.cuda.Stream | None,
        *,
        packed_cpu: torch.Tensor | None = None,
    ) -> torch.cuda.Event | _ImmediateEvent:
        if self.staging_gate_up_buffer is None or self.staging_down_buffer is None:
            raise RuntimeError("staging buffers are not initialized")
        idx = reservation.staging_slot_idx
        if self.staging_slot_state[idx] != 1 or self.staging_slot_generation[idx] != reservation.generation:
            raise RuntimeError("invalid staging reservation state")

        target_gate_up = self.staging_gate_up_buffer[idx]
        target_down = self.staging_down_buffer[idx]
        target_flat = self.staging_packed_buffer[idx] if self.staging_packed_buffer is not None else None
        if target_gate_up.is_cuda:
            active_stream = stream if stream is not None else torch.cuda.current_stream()
            with torch.cuda.stream(active_stream):
                self._copy_prefetch_weights(target_gate_up, target_down, gate_up_cpu, down_cpu,
                                            target_flat, packed_cpu, non_blocking=True)
                event = torch.cuda.Event(blocking=False)
                event.record(active_stream)
            self._staging_write_events[idx] = event
            return event

        self._copy_prefetch_weights(target_gate_up, target_down, gate_up_cpu, down_cpu,
                                    target_flat, packed_cpu, non_blocking=False)
        event = _ImmediateEvent()
        self._staging_write_events[idx] = event
        return event

    def mark_staging_ready(self, reservation: StagingReservation) -> bool:
        idx = reservation.staging_slot_idx
        if not (0 <= idx < self.num_staging_slots):
            return False
        if self.staging_slot_state[idx] != 1:
            return False
        if self.staging_slot_generation[idx] != reservation.generation:
            return False
        ready = self._staging_write_events.get(idx)
        if ready is None or not ready.query():
            return False
        self.staging_slot_state[idx] = 2
        return True

    def publish_ready_staging_to_active(
        self,
        reservation: StagingReservation,
        active_slot_idx: int,
        stream: torch.cuda.Stream | None,
    ) -> PublishedExpert | None:
        if self.staging_gate_up_buffer is None or self.staging_down_buffer is None:
            return None
        sidx = reservation.staging_slot_idx
        if not (0 <= sidx < self.num_staging_slots):
            return None
        if self.staging_slot_state[sidx] != 2:
            return None
        if self.staging_slot_generation[sidx] != reservation.generation:
            return None
        if not (0 <= active_slot_idx < self.num_slots):
            return None

        if self.gate_up_buffer.is_cuda:
            active_stream = stream if stream is not None else torch.cuda.current_stream()
            compute_stream = torch.cuda.current_stream(self.gate_up_buffer.device)
            with torch.cuda.stream(active_stream):
                if active_stream != compute_stream:
                    active_stream.wait_stream(compute_stream)
                self.gate_up_buffer[active_slot_idx].copy_(self.staging_gate_up_buffer[sidx], non_blocking=True)
                self.down_buffer[active_slot_idx].copy_(self.staging_down_buffer[sidx], non_blocking=True)
                consumed = torch.cuda.Event()
                consumed.record(active_stream)
        else:
            self.gate_up_buffer[active_slot_idx].copy_(self.staging_gate_up_buffer[sidx])
            self.down_buffer[active_slot_idx].copy_(self.staging_down_buffer[sidx])
            consumed = _ImmediateEvent()
        self._retire_staging(reservation, consumed)

        return PublishedExpert(
            layer_idx=reservation.layer_idx,
            expert_idx=reservation.expert_idx,
            active_slot_idx=active_slot_idx,
            staging_slot_idx=sidx,
            generation=reservation.generation,
        )

    def commit_published_expert(self, published: PublishedExpert) -> None:
        slot_idx = published.active_slot_idx
        expert_idx = published.expert_idx

        prev_expert = self.slot_to_expert[slot_idx]
        if prev_expert >= 0 and prev_expert in self.expert_to_slot:
            del self.expert_to_slot[prev_expert]
            self.expert_to_slot_lut[prev_expert] = -1
            self.cached_expert_mask[prev_expert] = False
            self.cached_expert_mask_host[prev_expert] = False

        self.slot_to_expert[slot_idx] = expert_idx
        self.slot_to_expert_lut[slot_idx] = expert_idx
        self.expert_to_slot[expert_idx] = slot_idx
        self.expert_to_slot_lut[expert_idx] = slot_idx
        self.cached_expert_mask[expert_idx] = True
        self.cached_expert_mask_host[expert_idx] = True
        self.active_slot_pending_expert[slot_idx] = -1
        self.slot_generation[slot_idx] += 1

        sidx = published.staging_slot_idx
        if 0 <= sidx < self.num_staging_slots and self.staging_slot_generation[sidx] == published.generation:
            # The D2D read may only be enqueued, not completed on the GPU.
            event = self._staging_retire_events.get(sidx)
            if event is None or event.query():
                self.staging_slot_state[sidx] = 0
                self.staging_slot_to_expert[sidx] = -1
                self._staging_retire_events.pop(sidx, None)

    def is_active_slot_pending(self, slot_idx: int) -> bool:
        if not (0 <= slot_idx < self.num_slots):
            return False
        return self.active_slot_pending_expert[slot_idx] >= 0

    def reserve_active_slot_for_prefetch(
        self,
        layer_idx: int,
        active_slot_idx: int,
        expert_idx: int,
    ) -> ActiveReservation | None:
        if not (0 <= active_slot_idx < self.num_slots):
            return None
        if self.active_slot_pending_expert[active_slot_idx] >= 0:
            return None

        prev_expert = self.slot_to_expert[active_slot_idx]
        mapped_previous = prev_expert >= 0 and prev_expert in self.expert_to_slot
        if mapped_previous:
            del self.expert_to_slot[prev_expert]
            if not (self.fused_lut_updates and self.expert_to_slot_lut.is_cuda):
                self.expert_to_slot_lut[prev_expert] = -1
                self.cached_expert_mask[prev_expert] = False
            self.cached_expert_mask_host[prev_expert] = False

        self.slot_to_expert[active_slot_idx] = -1
        if self.fused_lut_updates and self.expert_to_slot_lut.is_cuda:
            self._unmap_device_slot(
                previous_expert=int(prev_expert) if mapped_previous else -1,
                slot_idx=int(active_slot_idx),
            )
        else:
            self.slot_to_expert_lut[active_slot_idx] = -1
        self.active_slot_pending_expert[active_slot_idx] = int(expert_idx)
        self.slot_generation[active_slot_idx] += 1
        key = (active_slot_idx, self.slot_generation[active_slot_idx])
        if self.gate_up_buffer.is_cuda:
            # The caller enqueues unmap on the reader's compute stream. This
            # fence covers BOTH old graph readers and the unmap before DMA.
            unmapped = torch.cuda.Event()
            unmapped.record(torch.cuda.current_stream(self.gate_up_buffer.device))
            self._active_unmap_events[key] = unmapped
        else:
            self._active_unmap_events[key] = _ImmediateEvent()
        return ActiveReservation(
            layer_idx=int(layer_idx),
            active_slot_idx=int(active_slot_idx),
            expert_idx=int(expert_idx),
            generation=int(self.slot_generation[active_slot_idx]),
            prev_expert=int(prev_expert) if prev_expert is not None else -1,
        )

    def reserve_active_slot_for_prefetch_deferred(
        self,
        layer_idx: int,
        active_slot_idx: int,
        expert_idx: int,
    ) -> ActiveReservation | None:
        if not (0 <= active_slot_idx < self.num_slots):
            return None
        if self.active_slot_pending_expert[active_slot_idx] >= 0:
            return None

        staging = None
        if self.num_staging_slots:
            staging = self.reserve_staging_slot(expert_idx)
            if staging is None:
                return None
        prev_expert = self.slot_to_expert[active_slot_idx]
        self.active_slot_pending_expert[active_slot_idx] = int(expert_idx)
        self.slot_generation[active_slot_idx] += 1
        self._deferred_active_writes[(active_slot_idx, self.slot_generation[active_slot_idx])] = (
            _DeferredActiveWrite(staging=staging)
        )
        return ActiveReservation(
            layer_idx=int(layer_idx),
            active_slot_idx=int(active_slot_idx),
            expert_idx=int(expert_idx),
            generation=int(self.slot_generation[active_slot_idx]),
            prev_expert=int(prev_expert) if prev_expert is not None else -1,
        )

    def reserve_active_slot_for_prefetch_segment_safe(
        self,
        layer_idx: int,
        active_slot_idx: int,
        expert_idx: int,
    ) -> ActiveReservation | None:
        """Reserve an active slot without invalidating its current mapping.

        The caller must have ordered the transfer after a boundary at which all
        readers of the target segment are complete. The old LUT entry remains
        visible until ``commit_segment_safe_active_prefetch`` publishes the new
        expert at the target boundary.
        """
        if not (0 <= active_slot_idx < self.num_slots):
            return None
        if self.active_slot_pending_expert[active_slot_idx] >= 0:
            return None

        prev_expert = self.slot_to_expert[active_slot_idx]
        self.active_slot_pending_expert[active_slot_idx] = int(expert_idx)
        self.slot_generation[active_slot_idx] += 1
        return ActiveReservation(
            layer_idx=int(layer_idx),
            active_slot_idx=int(active_slot_idx),
            expert_idx=int(expert_idx),
            generation=int(self.slot_generation[active_slot_idx]),
            prev_expert=int(prev_expert) if prev_expert is not None else -1,
            segment_safe=True,
        )

    def begin_async_put_to_active(
        self,
        reservation: ActiveReservation,
        gate_up_cpu: ExpertTensor,
        down_cpu: ExpertTensor,
        stream: torch.cuda.Stream | None,
        *,
        packed_cpu: torch.Tensor | None = None,
    ) -> torch.cuda.Event | _ImmediateEvent:
        idx = reservation.active_slot_idx
        if not (0 <= idx < self.num_slots):
            raise RuntimeError("invalid active prefetch reservation slot")
        if self.slot_generation[idx] != reservation.generation:
            raise RuntimeError("stale active prefetch reservation")
        if self.active_slot_pending_expert[idx] != reservation.expert_idx:
            raise RuntimeError("invalid active prefetch reservation state")

        key = (idx, reservation.generation)
        deferred = self._deferred_active_writes.get(key)
        if deferred is not None:
            if deferred.ready is not None:
                raise RuntimeError("active prefetch transfer already submitted")
            if deferred.staging is not None:
                sidx = deferred.staging.staging_slot_idx
                deferred.gate_up = self.staging_gate_up_buffer[sidx]
                deferred.down = self.staging_down_buffer[sidx]
                if self.staging_packed_buffer is not None:
                    deferred.flat = self.staging_packed_buffer[sidx]
            else:
                # Explicit zero-staging configurations still require private
                # storage. Its allocator lifetime is protected below.
                if self.prefetch_packed_transfer:
                    gate_shape, down_shape = self.gate_up_buffer[idx].shape, self.down_buffer[idx].shape
                    gate_numel = self.gate_up_buffer[idx].numel()
                    deferred.flat = torch.empty(gate_numel + self.down_buffer[idx].numel(),
                                                device=self.gate_up_buffer.device, dtype=self.gate_up_buffer.dtype)
                    deferred.gate_up = deferred.flat[:gate_numel].view(gate_shape)
                    deferred.down = deferred.flat[gate_numel:].view(down_shape)
                else:
                    deferred.gate_up = torch.empty_like(self.gate_up_buffer[idx])
                    deferred.down = torch.empty_like(self.down_buffer[idx])
            target_gate_up, target_down = deferred.gate_up, deferred.down
        else:
            if not reservation.segment_safe and key not in self._active_unmap_events:
                raise RuntimeError("active prefetch has no unmap fence")
            target_gate_up = self.gate_up_buffer[idx]
            target_down = self.down_buffer[idx]
        target_flat = deferred.flat if deferred is not None else None
        if target_gate_up.is_cuda:
            active_stream = stream if stream is not None else torch.cuda.current_stream()
            allocation_stream = torch.cuda.current_stream(target_gate_up.device)
            with torch.cuda.stream(active_stream):
                if deferred is None and not reservation.segment_safe:
                    active_stream.wait_event(self._active_unmap_events[key])
                elif deferred is not None and deferred.staging is None:
                    active_stream.wait_stream(allocation_stream)
                self._copy_prefetch_weights(target_gate_up, target_down, gate_up_cpu, down_cpu,
                                            target_flat, packed_cpu, non_blocking=True)
                if deferred is not None and deferred.staging is None:
                    target_gate_up.record_stream(active_stream)
                    target_down.record_stream(active_stream)
                event = torch.cuda.Event(blocking=False)
                event.record(active_stream)
            if deferred is not None:
                deferred.ready = event
            else:
                self._active_write_events[key] = event
            return event

        self._copy_prefetch_weights(target_gate_up, target_down, gate_up_cpu, down_cpu,
                                    target_flat, packed_cpu, non_blocking=False)
        event = _ImmediateEvent()
        if deferred is not None:
            deferred.ready = event
        else:
            self._active_write_events[key] = event
        return event

    @staticmethod
    def _copy_prefetch_weights(target_gate, target_down, gate_cpu, down_cpu,
                               target_flat, packed_cpu, *, non_blocking):
        if (target_flat is not None and packed_cpu is not None
                and tuple(target_gate.shape) == tuple(gate_cpu.shape)
                and tuple(target_down.shape) == tuple(down_cpu.shape)):
            if (packed_cpu.device.type != "cpu" or packed_cpu.ndim != 1
                    or not packed_cpu.is_contiguous() or packed_cpu.numel() != target_flat.numel()):
                raise ValueError("invalid packed CPU expert weights")
            target_flat.copy_(packed_cpu, non_blocking=non_blocking)
        else:
            copy_expert_tensor(target_gate, gate_cpu, non_blocking=non_blocking)
            copy_expert_tensor(target_down, down_cpu, non_blocking=non_blocking)

    def _commit_deferred_weights(self, reservation: ActiveReservation, *, wait_on_compute: bool = False) -> bool:
        """Enqueue weights before LUT publication on the reader compute stream.

        Earlier graphs on that stream keep the old weights through their last
        GEMM; later graphs see both new weights and the following LUT update.
        """
        key = (reservation.active_slot_idx, reservation.generation)
        state = self._deferred_active_writes.get(key)
        if state is None or state.ready is None:
            return False
        if not state.ready.query() and not (wait_on_compute and self.gate_up_buffer.is_cuda):
            return False
        idx = reservation.active_slot_idx
        if self.gate_up_buffer.is_cuda:
            compute = torch.cuda.current_stream(self.gate_up_buffer.device)
            compute.wait_event(state.ready)
            if self.deferred_weight_copy == "triton":
                from nanovllm.expert.cache_copy import copy_expert_pair
                copy_expert_pair(self.gate_up_buffer[idx], self.down_buffer[idx], state.gate_up, state.down)
            else:
                self.gate_up_buffer[idx].copy_(state.gate_up, non_blocking=True)
                self.down_buffer[idx].copy_(state.down, non_blocking=True)
            consumed = torch.cuda.Event()
            consumed.record(compute)
            if state.staging is None:
                state.gate_up.record_stream(compute)
                state.down.record_stream(compute)
        else:
            self.gate_up_buffer[idx].copy_(state.gate_up)
            self.down_buffer[idx].copy_(state.down)
            consumed = _ImmediateEvent()
        if state.staging is not None:
            self._retire_staging(state.staging, consumed)
        del self._deferred_active_writes[key]
        return True

    def commit_active_prefetch(self, reservation: ActiveReservation) -> PublishedExpert | None:
        slot_idx = reservation.active_slot_idx
        expert_idx = reservation.expert_idx
        if not (0 <= slot_idx < self.num_slots):
            return None
        if self.slot_generation[slot_idx] != reservation.generation:
            return None
        if self.active_slot_pending_expert[slot_idx] != expert_idx:
            return None
        key = (slot_idx, reservation.generation)
        ready = self._active_write_events.get(key)
        if ready is None or not ready.query():
            return None
        self._active_write_events.pop(key)
        self._active_unmap_events.pop(key, None)

        self.slot_to_expert[slot_idx] = expert_idx
        self.expert_to_slot[expert_idx] = slot_idx
        if self.fused_lut_updates and self.expert_to_slot_lut.is_cuda:
            self._publish_device_slot(
                previous_expert=-1,
                expert_idx=int(expert_idx),
                slot_idx=int(slot_idx),
                evict_previous=False,
            )
        else:
            self.slot_to_expert_lut[slot_idx] = expert_idx
            self.expert_to_slot_lut[expert_idx] = slot_idx
            self.cached_expert_mask[expert_idx] = True
        self.cached_expert_mask_host[expert_idx] = True
        self.active_slot_pending_expert[slot_idx] = -1
        return PublishedExpert(
            layer_idx=reservation.layer_idx,
            expert_idx=expert_idx,
            active_slot_idx=slot_idx,
            staging_slot_idx=-1,
            generation=reservation.generation,
        )

    def commit_segment_safe_active_prefetch(
        self, reservation: ActiveReservation, *, wait_on_compute: bool = False,
    ) -> PublishedExpert | None:
        """Publish a direct H2D write at its target-segment boundary."""
        if not reservation.segment_safe:
            return None
        slot_idx = reservation.active_slot_idx
        expert_idx = reservation.expert_idx
        if not (0 <= slot_idx < self.num_slots):
            return None
        if self.slot_generation[slot_idx] != reservation.generation:
            return None
        if self.active_slot_pending_expert[slot_idx] != expert_idx:
            return None
        prev_expert = int(reservation.prev_expert)
        if self.slot_to_expert[slot_idx] != prev_expert:
            return None

        key = (slot_idx, reservation.generation)
        ready = self._active_write_events.get(key)
        if ready is None:
            return None
        if not ready.query():
            if not (wait_on_compute and self.gate_up_buffer.is_cuda):
                return None
            torch.cuda.current_stream(self.gate_up_buffer.device).wait_event(ready)
        self._active_write_events.pop(key)

        mapped_previous = prev_expert >= 0 and prev_expert in self.expert_to_slot
        if mapped_previous:
            del self.expert_to_slot[prev_expert]
            if self.device_lut_scalar_copy:
                self._set_expert_to_slot_lut(prev_expert, -1)
                self._set_cached_expert_mask(prev_expert, False)
            elif not (self.fused_lut_updates and self.expert_to_slot_lut.is_cuda):
                self.expert_to_slot_lut[prev_expert] = -1
                self.cached_expert_mask[prev_expert] = False
            self.cached_expert_mask_host[prev_expert] = False

        self.slot_to_expert[slot_idx] = expert_idx
        self.expert_to_slot[expert_idx] = slot_idx
        if self.device_lut_scalar_copy:
            self._set_slot_to_expert_lut(slot_idx, expert_idx)
            self._set_expert_to_slot_lut(expert_idx, slot_idx)
            self._set_cached_expert_mask(expert_idx, True)
        elif self.fused_lut_updates and self.expert_to_slot_lut.is_cuda:
            self._publish_device_slot(
                previous_expert=prev_expert if mapped_previous else -1,
                expert_idx=expert_idx,
                slot_idx=slot_idx,
                evict_previous=mapped_previous,
            )
        else:
            self.slot_to_expert_lut[slot_idx] = expert_idx
            self.expert_to_slot_lut[expert_idx] = slot_idx
            self.cached_expert_mask[expert_idx] = True
        self.cached_expert_mask_host[expert_idx] = True
        self.active_slot_pending_expert[slot_idx] = -1
        return PublishedExpert(
            layer_idx=reservation.layer_idx,
            expert_idx=expert_idx,
            active_slot_idx=slot_idx,
            staging_slot_idx=-1,
            generation=reservation.generation,
        )

    def commit_deferred_active_prefetch(
        self, reservation: ActiveReservation, *, wait_on_compute: bool = False,
    ) -> PublishedExpert | None:
        slot_idx = reservation.active_slot_idx
        expert_idx = reservation.expert_idx
        if not (0 <= slot_idx < self.num_slots):
            return None
        if self.slot_generation[slot_idx] != reservation.generation:
            return None
        if self.active_slot_pending_expert[slot_idx] != expert_idx:
            return None
        prev_expert = int(getattr(reservation, "prev_expert", -1))
        if prev_expert >= 0 and self.slot_to_expert[slot_idx] != prev_expert:
            return None
        if not self._commit_deferred_weights(reservation, wait_on_compute=wait_on_compute):
            return None

        mapped_previous = prev_expert >= 0 and prev_expert in self.expert_to_slot
        if mapped_previous:
            del self.expert_to_slot[prev_expert]
            if self.device_lut_scalar_copy:
                self._set_expert_to_slot_lut(prev_expert, -1)
                self._set_cached_expert_mask(prev_expert, False)
            elif not (self.fused_lut_updates and self.expert_to_slot_lut.is_cuda):
                self.expert_to_slot_lut[prev_expert] = -1
                self.cached_expert_mask[prev_expert] = False
            self.cached_expert_mask_host[prev_expert] = False

        self.slot_to_expert[slot_idx] = expert_idx
        self.expert_to_slot[expert_idx] = slot_idx
        if self.device_lut_scalar_copy:
            self._set_slot_to_expert_lut(slot_idx, expert_idx)
            self._set_expert_to_slot_lut(expert_idx, slot_idx)
            self._set_cached_expert_mask(expert_idx, True)
        elif self.fused_lut_updates and self.expert_to_slot_lut.is_cuda:
            self._publish_device_slot(
                previous_expert=int(prev_expert) if mapped_previous else -1,
                expert_idx=int(expert_idx),
                slot_idx=int(slot_idx),
                evict_previous=bool(mapped_previous),
            )
        else:
            self.slot_to_expert_lut[slot_idx] = expert_idx
            self.expert_to_slot_lut[expert_idx] = slot_idx
            self.cached_expert_mask[expert_idx] = True
        self.cached_expert_mask_host[expert_idx] = True
        self.active_slot_pending_expert[slot_idx] = -1
        return PublishedExpert(
            layer_idx=reservation.layer_idx,
            expert_idx=expert_idx,
            active_slot_idx=slot_idx,
            staging_slot_idx=-1,
            generation=reservation.generation,
        )

    def commit_deferred_active_prefetch_host_only(
        self,
        reservation: ActiveReservation,
        *,
        wait_on_compute: bool = False,
    ) -> PublishedExpert | None:
        """Commit deferred host mappings without per-ticket device writes."""
        slot_idx = reservation.active_slot_idx
        expert_idx = reservation.expert_idx
        if not (0 <= slot_idx < self.num_slots):
            return None
        if self.slot_generation[slot_idx] != reservation.generation:
            return None
        if self.active_slot_pending_expert[slot_idx] != expert_idx:
            return None
        prev_expert = int(getattr(reservation, "prev_expert", -1))
        if prev_expert >= 0 and self.slot_to_expert[slot_idx] != prev_expert:
            return None
        if not self._commit_deferred_weights(reservation, wait_on_compute=wait_on_compute):
            return None

        if prev_expert >= 0 and prev_expert in self.expert_to_slot:
            del self.expert_to_slot[prev_expert]
            self.cached_expert_mask_host[prev_expert] = False

        self.slot_to_expert[slot_idx] = expert_idx
        self.expert_to_slot[expert_idx] = slot_idx
        self.cached_expert_mask_host[expert_idx] = True
        self.active_slot_pending_expert[slot_idx] = -1
        return PublishedExpert(
            layer_idx=reservation.layer_idx,
            expert_idx=expert_idx,
            active_slot_idx=slot_idx,
            staging_slot_idx=-1,
            generation=reservation.generation,
        )

    def apply_deferred_active_prefetch_device_updates(
        self,
        updates: list[tuple[int, int, int]],
    ) -> None:
        """Publish final LUT/mask state for a sequence of host-only commits.

        Each update is ``(active_slot_idx, expert_idx, prev_expert_idx)``.
        Values are gathered from the final host mappings so repeated eviction
        and remapping within one batch have ticket-order-equivalent results.
        """
        if not updates:
            return
        device = self.expert_to_slot_lut.device
        slot_ids_host = sorted({int(update[0]) for update in updates})
        expert_ids_host = sorted(
            {int(update[1]) for update in updates}
            | {
                int(update[2])
                for update in updates
                if int(update[2]) >= 0
            }
        )
        slot_ids = torch.tensor(slot_ids_host, dtype=torch.int64, device=device)
        slot_values = torch.tensor(
            [int(self.slot_to_expert[slot_idx]) for slot_idx in slot_ids_host],
            dtype=torch.int64,
            device=device,
        )
        self.slot_to_expert_lut[slot_ids] = slot_values

        if expert_ids_host:
            expert_ids = torch.tensor(
                expert_ids_host,
                dtype=torch.int64,
                device=device,
            )
            expert_slot_values = torch.tensor(
                [
                    int(self.expert_to_slot.get(expert_idx, -1))
                    for expert_idx in expert_ids_host
                ],
                dtype=torch.int64,
                device=device,
            )
            expert_mask_values = torch.tensor(
                [
                    expert_idx in self.expert_to_slot
                    for expert_idx in expert_ids_host
                ],
                dtype=torch.bool,
                device=device,
            )
            self.expert_to_slot_lut[expert_ids] = expert_slot_values
            self.cached_expert_mask[expert_ids] = expert_mask_values

    def cancel_deferred_active_prefetch(self, reservation: ActiveReservation) -> None:
        slot_idx = reservation.active_slot_idx
        if not (0 <= slot_idx < self.num_slots):
            return
        state = self._deferred_active_writes.pop((slot_idx, reservation.generation), None)
        if state is None:
            return
        if state.staging is not None:
            self._retire_staging(state.staging, state.ready or _ImmediateEvent())
        if (self.slot_generation[slot_idx] == reservation.generation
                and self.active_slot_pending_expert[slot_idx] == reservation.expert_idx):
            self.active_slot_pending_expert[slot_idx] = -1

    def cancel_segment_safe_active_prefetch(self, reservation: ActiveReservation) -> None:
        """Cancel a direct write and invalidate any resident it overwrote."""
        slot_idx = reservation.active_slot_idx
        if not (0 <= slot_idx < self.num_slots):
            return
        key = (slot_idx, reservation.generation)
        ready = self._active_write_events.pop(key, None)
        current = (
            self.slot_generation[slot_idx] == reservation.generation
            and self.active_slot_pending_expert[slot_idx] == reservation.expert_idx
        )
        if not current:
            return
        if ready is None:
            # No DMA was submitted, so the old resident is still valid.
            self.active_slot_pending_expert[slot_idx] = -1
            return
        if self.gate_up_buffer.is_cuda:
            torch.cuda.current_stream(self.gate_up_buffer.device).wait_event(ready)

        prev_expert = int(reservation.prev_expert)
        mapped_previous = prev_expert >= 0 and prev_expert in self.expert_to_slot
        if mapped_previous:
            del self.expert_to_slot[prev_expert]
            self.cached_expert_mask_host[prev_expert] = False
        self.slot_to_expert[slot_idx] = -1
        if self.fused_lut_updates and self.expert_to_slot_lut.is_cuda:
            self._unmap_device_slot(
                previous_expert=prev_expert if mapped_previous else -1,
                slot_idx=slot_idx,
            )
        else:
            self.slot_to_expert_lut[slot_idx] = -1
            if mapped_previous:
                self.expert_to_slot_lut[prev_expert] = -1
                self.cached_expert_mask[prev_expert] = False
        self.active_slot_pending_expert[slot_idx] = -1

    def get_slot_idx(self, expert_idx: int) -> int:
        return self.expert_to_slot.get(expert_idx, -1)

    def is_cached_cpu(self, expert_idx: int) -> bool:
        return int(expert_idx) in self.expert_to_slot

    def is_pending_cpu(self, expert_idx: int) -> bool:
        return int(expert_idx) in self.active_slot_pending_expert

    def remap_experts_to_slots(self, selected_experts: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Map original expert ids to slot ids; uncached experts are marked as -1."""
        flat_selected = selected_experts.reshape(-1).to(torch.int64)
        slot_indices = self.expert_to_slot_lut.index_select(0, flat_selected).reshape_as(selected_experts)
        gpu_mask = slot_indices >= 0
        return slot_indices, gpu_mask

    def get_layer_buffers(self) -> tuple[torch.Tensor, torch.Tensor]:
        return self.gate_up_buffer, self.down_buffer

    def get_cached_expert_mask(self) -> torch.Tensor:
        return self.cached_expert_mask

    def get_cached_expert_mask_host(self) -> np.ndarray:
        return self.cached_expert_mask_host

    def get_slot_to_expert_lut(self) -> torch.Tensor:
        return self.slot_to_expert_lut

    def get_cache_fill_no_cpu_flag_buffers(self) -> tuple[torch.Tensor, torch.Tensor]:
        device = self.expert_to_slot_lut.device
        flags = self._cache_fill_no_cpu_flag_device
        if flags is None or flags.device != device or flags.size(1) != self.num_experts:
            flags = torch.empty((2, self.num_experts), dtype=torch.bool, device=device)
            self._cache_fill_no_cpu_flag_device = flags
        host = self._cache_fill_no_cpu_flag_host
        if host is None or host.size(1) != self.num_experts:
            host_kwargs = {"pin_memory": True} if device.type == "cuda" else {}
            host = torch.empty((2, self.num_experts), dtype=torch.bool, device="cpu", **host_kwargs)
            self._cache_fill_no_cpu_flag_host = host
        return flags, host

    def get_cpu_expert_weights(self, expert_idx: int) -> dict[str, torch.Tensor] | None:
        return self.cpu_expert_pool.get(expert_idx)
