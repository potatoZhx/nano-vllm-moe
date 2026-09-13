"""Measured transfer costs and per-bucket segment admission windows."""
from collections import defaultdict
import math
import statistics
from time import perf_counter

import torch

from nanovllm.expert.cpu_weights import CpuExpertWeights
from nanovllm.expert.prefetcher.adaptive_budget import AdaptiveVerifyBudgetMixin


class CalibratedPrefetchMixin(AdaptiveVerifyBudgetMixin):
    def calibrate_transfer_costs(self):
        """Measure the configured packed/unpacked copy path without cache mutation."""
        pools = [p for p in self.cpu_expert_pool.values() if p]
        if not pools or not torch.cuda.is_available():
            raise RuntimeError("automatic transfer calibration requires CUDA expert weights")
        samples, host_samples, publication_samples = [], [], []
        sizes = []
        stream = self.transfer_stream
        torch.cuda.synchronize()
        for index in sorted({0, len(pools) // 2, len(pools) - 1}):
            weights = next(iter(pools[index].values()))
            gate, down = weights["gate_up"], weights["down"]
            flat = torch.empty(gate.numel() + down.numel(), dtype=gate.dtype, device="cuda")
            target_gate = flat[:gate.numel()].view(gate.shape)
            target_down = flat[gate.numel():].view(down.shape)
            published = torch.empty_like(flat)
            packed = weights.get("packed")
            packed_cpu = (packed.flat if getattr(self.config, "prefetch_packed_transfer", False)
                          and isinstance(packed, CpuExpertWeights) and packed.gate_up is gate
                          and packed.down is down else None)
            cache = next(iter(self.layer_caches.values()))
            for repeat in range(8):
                start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                with torch.cuda.stream(stream):
                    start.record(stream)
                    host_start = perf_counter()
                    cache._copy_prefetch_weights(target_gate, target_down, gate, down,
                                                 flat, packed_cpu, non_blocking=True)
                    host_ms = (perf_counter() - host_start) * 1000
                    end.record(stream)
                end.synchronize()
                if repeat:
                    samples.append(start.elapsed_time(end))
                    host_samples.append(host_ms)
                    sizes.append(flat.numel() * flat.element_size())
                with torch.cuda.stream(stream):
                    start.record(stream)
                    published[:gate.numel()].copy_(flat[:gate.numel()], non_blocking=True)
                    published[gate.numel():].copy_(flat[gate.numel():], non_blocking=True)
                    end.record(stream)
                end.synchronize()
                if repeat:
                    publication_samples.append(start.elapsed_time(end))
        rates = [size / ms for size, ms in zip(sizes, samples)]
        self._calibrated_bytes_per_ms = statistics.median(rates)
        self._calibrated_publication_ms = statistics.median(publication_samples)
        self._calibrated_host_enqueue_ms = statistics.median(host_samples)
        self._transfer_calibration = dict(
            samples_ms=samples, bytes=sizes, bytes_per_ms=self._calibrated_bytes_per_ms,
            bandwidth_GBps=self._calibrated_bytes_per_ms / 1e6,
            expert_transfer_ms=statistics.median(samples),
            publication_ms=self._calibrated_publication_ms,
            host_enqueue_ms=self._calibrated_host_enqueue_ms)
        return dict(self._transfer_calibration)

    def record_segment_compute_ms(self, phase, segment_id, compute_ms, bucket=1):
        if not math.isfinite(compute_ms) or compute_ms <= 0:
            return
        if not hasattr(self, "_segment_cost_ms"):
            self._segment_cost_ms = {}
            self._segment_cost_samples = defaultdict(list)
        key = (str(phase), int(bucket), int(segment_id))
        samples = self._segment_cost_samples[key]
        if getattr(self, "_cost_calibrating", False):
            samples.append(float(compute_ms))
            # Discard the first observation, which can include lazy initialization.
            if len(samples) > 1:
                self._segment_cost_ms[key] = statistics.median(samples[1:])
        else:
            previous = self._segment_cost_ms.get(key, float(compute_ms))
            alpha = float(self.config.predictive_budget_ema_alpha)
            self._segment_cost_ms[key] = (1 - alpha) * previous + alpha * float(compute_ms)
            self._profile["predictive_cyclic_online_cost_samples"] += 1

    def prepare_segment_prefetch(self, phase, segment_id, bucket):
        """Release this batch only at its compute-stream boundary, after publication."""
        self._segment_cost_context = (str(phase), int(bucket), int(segment_id))
        if getattr(self.config, "predictive_segment_fence", False):
            adaptive = phase == "verify" and getattr(self.config, "predictive_adaptive_verify_budget", False)
            boundary = torch.cuda.Event(enable_timing=True) if adaptive else torch.cuda.Event()
            boundary.record(torch.cuda.current_stream())
            for stream in self.transfer_streams:
                stream.wait_event(boundary)
            self._profile["predictive_cyclic_segment_fence_count"] += 1
            if adaptive:
                self.prepare_adaptive_verify_budget(self._segment_cost_context, boundary)

    def segment_transfer_budget_ms(self, phase, fallback):
        if not getattr(self.config, "predictive_dynamic_budget", False):
            return fallback
        context = getattr(self, "_segment_cost_context", None)
        elapsed = getattr(self, "_segment_cost_ms", {}).get(context)
        if elapsed is None:
            self._profile[f"predictive_cyclic_{phase}_uncalibrated_budget_count"] += 1
            return fallback
        ratio = float(getattr(self.config, f"predictive_{phase}_budget_ratio"))
        # The submit loop accumulates H2D milliseconds. Convert the whole
        # deadline to that unit while reserving publication cost PER expert.
        transfer_ms = getattr(self, "_transfer_calibration", {}).get("expert_transfer_ms", 0)
        publication_ms = getattr(self, "_calibrated_publication_ms", 0)
        share = transfer_ms / (transfer_ms + publication_ms) if transfer_ms > 0 else 1
        budget = max(1e-9, ratio * elapsed * share)
        if phase == "verify" and getattr(self.config, "predictive_adaptive_verify_budget", False):
            budget = self.adaptive_verify_budget_ms(context, elapsed, ratio)
        self._profile[f"predictive_cyclic_{phase}_deadline_budget_ms"] += budget
        self._profile[f"predictive_cyclic_{phase}_deadline_budget_count"] += 1
        return budget

    def calibrated_cost_snapshot(self):
        return dict(transfer=getattr(self, "_transfer_calibration", {}),
                    adaptive_verify=self.adaptive_verify_snapshot(),
                    segments=[dict(phase=k[0], bucket=k[1], segment=k[2], ms=v,
                                   warmup_samples=len(self._segment_cost_samples[k]))
                              for k, v in sorted(getattr(self, "_segment_cost_ms", {}).items())])
