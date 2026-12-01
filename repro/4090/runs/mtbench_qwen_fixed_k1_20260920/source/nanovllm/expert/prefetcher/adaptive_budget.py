"""Verify admission with asynchronous device deadline feedback."""
from dataclasses import asdict, dataclass
import math
from time import perf_counter

import torch


@dataclass
class VerifyBudgetState:
    transfer_ms: float
    launch_ms: float = 0.0
    multiplier: float = 1.0
    on_time_streak: int = 0
    observations: int = 0
    warmup_observations: int = 0
    late_count: int = 0
    dma_late_count: int = 0
    last_capacity: int = 0
    min_capacity: int | None = None
    max_capacity: int = 0
    last_submitted: int = 0
    last_overrun_ms: float = 0.0
    last_dma_overrun_ms: float = 0.0


class AdaptiveVerifyBudgetMixin:
    def _verify_budget_state(self, key):
        if not hasattr(self, "_adaptive_verify_states"):
            self._adaptive_verify_states = {}
        if key not in self._adaptive_verify_states:
            self._adaptive_verify_states[key] = VerifyBudgetState(
                transfer_ms=float(self._transfer_calibration["expert_transfer_ms"]))
        return self._adaptive_verify_states[key]

    def prepare_adaptive_verify_budget(self, key, boundary):
        self.poll_adaptive_verify_feedback()
        self._adaptive_verify_batch = dict(key=key, boundary=boundary, graph_end=None,
                                          transfer_start=None, submitted=0)

    def mark_adaptive_verify_graph_end(self, event):
        batch = getattr(self, "_adaptive_verify_batch", None)
        if batch is not None:
            batch["graph_end"] = event

    def adaptive_verify_budget_ms(self, key, source_ms, ratio):
        state = self._verify_budget_state(key)
        nominal = float(self._transfer_calibration["expert_transfer_ms"])
        publication = float(self._calibrated_publication_ms)
        window = max(0.0, ratio * source_ms - state.launch_ms) * state.multiplier
        capacity = max(0, math.floor(window / (state.transfer_ms + publication)))
        state.last_capacity = capacity
        state.min_capacity = capacity if state.min_capacity is None else min(state.min_capacity, capacity)
        state.max_capacity = max(state.max_capacity, capacity)
        batch = getattr(self, "_adaptive_verify_batch", None)
        if batch is not None:
            batch.update(window_ms=window, nominal_ms=nominal, transfer_ms=state.transfer_ms,
                         publication_ms=publication, host_start=perf_counter(), capacity=capacity)
        self._profile["predictive_adaptive_verify_budget_count"] += 1
        self._profile["predictive_adaptive_verify_capacity_sum"] += capacity
        # The existing loop accumulates nominal H2D milliseconds. Keep its units.
        return max(1e-9, window * nominal / (state.transfer_ms + publication))

    def adaptive_verify_can_admit(self, submitted, used_nominal_ms, next_nominal_ms):
        batch = getattr(self, "_adaptive_verify_batch", None)
        if batch is None or "window_ms" not in batch:
            return True
        graph_end = batch["graph_end"]
        if graph_end is not None and graph_end.query():
            self._profile["predictive_adaptive_verify_source_finished_stop_count"] += 1
            return False
        stretch = batch["transfer_ms"] / batch["nominal_ms"]
        host_ms = max(0.0, (perf_counter() - batch["host_start"]) * 1000)
        # CPU preparation and already queued DMA overlap; do not add both.
        finish_ms = (max(host_ms, used_nominal_ms * stretch)
                     + next_nominal_ms * stretch + (submitted + 1) * batch["publication_ms"])
        if finish_ms > batch["window_ms"]:
            self._profile["predictive_adaptive_verify_remaining_window_stop_count"] += 1
            return False
        return True

    def mark_adaptive_verify_transfer_start(self):
        batch = getattr(self, "_adaptive_verify_batch", None)
        if batch is not None and batch["transfer_start"] is None:
            event = torch.cuda.Event(enable_timing=True)
            event.record(self.transfer_stream)
            batch["transfer_start"] = event

    def finish_adaptive_verify_batch(self, submitted):
        batch = getattr(self, "_adaptive_verify_batch", None)
        self._adaptive_verify_batch = None
        if not submitted or batch is None:
            return
        assert batch["graph_end"] is not None and batch["transfer_start"] is not None
        event = torch.cuda.Event(enable_timing=True)
        event.record(self.transfer_stream)
        batch.update(transfer_end=event, submitted=submitted,
                     warmup=bool(getattr(self, "_cost_calibrating", False)))
        if not hasattr(self, "_adaptive_verify_pending"):
            self._adaptive_verify_pending = []
        self._adaptive_verify_pending.append(batch)

    def observe_adaptive_verify_feedback(self, key, *, source_ms, launch_ms, transfer_ms,
                                         submitted, capacity, warmup=False):
        if submitted <= 0 or not all(math.isfinite(x) and x >= 0
                                    for x in (source_ms, launch_ms, transfer_ms)) or transfer_ms == 0:
            return
        state = self._verify_budget_state(key)
        alpha = float(self.config.predictive_budget_ema_alpha)
        state.transfer_ms = (1 - alpha) * state.transfer_ms + alpha * transfer_ms / submitted
        state.launch_ms = (1 - alpha) * state.launch_ms + alpha * launch_ms
        overrun = max(0.0, launch_ms + transfer_ms
                      + submitted * self._calibrated_publication_ms - source_ms)
        state.observations += 1
        state.warmup_observations += int(warmup)
        state.last_submitted = submitted
        state.last_overrun_ms = overrun
        state.last_dma_overrun_ms = max(0.0, launch_ms + transfer_ms - source_ms)
        state.dma_late_count += int(state.last_dma_overrun_ms > .05)
        if overrun > 0.05:
            state.multiplier = max(.25, state.multiplier * .8)
            state.on_time_streak = 0
            state.late_count += 1
            self._profile["predictive_adaptive_verify_deadline_miss_count"] += 1
            self._profile["predictive_adaptive_verify_overrun_ms"] += overrun
        else:
            # Candidate-starved batches do not demonstrate that a larger budget fits.
            state.on_time_streak = state.on_time_streak + 1 if submitted >= capacity else 0
            if state.on_time_streak >= 4:
                state.multiplier = min(1.0, state.multiplier + .05)
                state.on_time_streak = 0
        self._profile["predictive_adaptive_verify_feedback_count"] += 1

    def poll_adaptive_verify_feedback(self, block=False):
        remaining = []
        for batch in getattr(self, "_adaptive_verify_pending", []):
            end, graph_end = batch["transfer_end"], batch["graph_end"]
            if block:
                end.synchronize()
                graph_end.synchronize()
            elif not end.query() or not graph_end.query():
                remaining.append(batch)
                continue
            self.observe_adaptive_verify_feedback(
                batch["key"], source_ms=batch["boundary"].elapsed_time(graph_end),
                launch_ms=max(0.0, batch["boundary"].elapsed_time(batch["transfer_start"])),
                transfer_ms=batch["transfer_start"].elapsed_time(end),
                submitted=batch["submitted"], capacity=batch.get("capacity", batch["submitted"]),
                warmup=batch["warmup"])
        self._adaptive_verify_pending = remaining

    def adaptive_verify_snapshot(self):
        return [dict(bucket=key[1], segment=key[2], **asdict(state))
                for key, state in sorted(getattr(self, "_adaptive_verify_states", {}).items())]
