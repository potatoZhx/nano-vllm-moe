"""Profile collection for ModelRunner (mixin + helpers).

Extracted verbatim from engine/model_runner.py in the 2026-08 structural
refactor: the canonical get_profile aggregation and torch-profile export.
"""
import json
import os
from functools import wraps
from time import perf_counter

import torch

from nanovllm.expert.prefetcher import DualQueuePrefetchRuntime


def nvtx_range(name: str):
    """Annotate a ModelRunner method while remaining a no-op by default."""
    def decorate(function):
        @wraps(function)
        def wrapped(self, *args, **kwargs):
            self._nvtx_push(name)
            try:
                return function(self, *args, **kwargs)
            finally:
                self._nvtx_pop()
        return wrapped
    return decorate


def _export_torch_profile_summary(prof, profile_dir: str, stem: str, rank: int, extra: dict) -> None:
    trace_path = os.path.join(profile_dir, f"{stem}_rank{rank}.json")
    summary_path = os.path.join(profile_dir, f"{stem}_rank{rank}_summary.json")
    prof.export_chrome_trace(trace_path)
    events = []
    for evt in prof.key_averages():
        events.append(
            {
                "key": evt.key,
                "count": int(evt.count),
                "self_cpu_time_total_us": float(evt.self_cpu_time_total),
                "cpu_time_total_us": float(evt.cpu_time_total),
                "self_cuda_time_total_us": float(getattr(evt, "self_cuda_time_total", 0.0)),
                "cuda_time_total_us": float(getattr(evt, "cuda_time_total", 0.0)),
            }
        )
    events_by_cuda = sorted(events, key=lambda x: x["self_cuda_time_total_us"], reverse=True)
    events_by_cpu = sorted(events, key=lambda x: x["self_cpu_time_total_us"], reverse=True)
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "trace_path": trace_path,
                **extra,
                "top_self_cuda_events": events_by_cuda[:80],
                "top_self_cpu_events": events_by_cpu[:80],
            },
            f,
            ensure_ascii=True,
            indent=2,
        )




def _cpu_model_name() -> str:
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as stream:
            for line in stream:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return "unknown"


class ProfilingMixin:
    def _dual_queue_timing_flush_block(self, *, reset: bool) -> bool:
        """Whether profile collection must wait for segment timing events."""
        return (
            bool(reset)
            or not self._dual_queue_prefetch_enabled()
            or bool(
                getattr(
                    getattr(self, "config", None),
                    "dual_queue_timing_block",
                    False,
                )
            )
        )

    def _nvtx_push(self, name: str) -> None:
        if (
            bool(getattr(self, "_nvtx_ranges_enabled", False))
            and torch.cuda.is_available()
        ):
            torch.cuda.nvtx.range_push(str(name))

    def _nvtx_pop(self) -> None:
        if (
            bool(getattr(self, "_nvtx_ranges_enabled", False))
            and torch.cuda.is_available()
        ):
            torch.cuda.nvtx.range_pop()

    def _record_verify_length_bucket(
        self,
        *,
        verify_lengths: list[int],
        token_count: int,
        forward_ms: float,
        used_graph: bool,
        moe_profile: dict[str, float],
    ) -> None:
        if not (self.profile_enabled and self.rank == 0):
            return
        bucket_len = max(
            (int(length) for length in verify_lengths),
            default=int(token_count),
        )
        moe_count = float(moe_profile.get("moe_profile_count", 0.0) or 0.0)
        active_per_layer = 0.0
        miss_per_layer = 0.0
        if moe_count > 0.0:
            active_per_layer = float(
                moe_profile.get("pre_transfer_active_count_sum", 0.0) or 0.0
            ) / moe_count
            miss_per_layer = float(
                moe_profile.get("pre_transfer_cache_miss_sum", 0.0) or 0.0
            ) / moe_count
        with self._prefetch_profile_lock:
            bucket = self._verify_length_buckets[int(bucket_len)]
            bucket["call_count"] += 1.0
            bucket["forward_ms_sum"] += float(forward_ms)
            bucket["token_count_sum"] += float(token_count)
            bucket["graph_hit_count"] += 1.0 if used_graph else 0.0
            bucket["active_per_layer_sum"] += active_per_layer
            bucket["miss_per_layer_sum"] += miss_per_layer

    def get_profile(self, reset: bool = False) -> dict:
        self._ensure_prefetch_internal_state()
        if self.rank != 0:
            return {}
        self._poll_verify_layer_timing_events()
        self._poll_verify_stream_timings(block=bool(reset))
        self._poll_latency_cuda_timings(block=bool(reset))
        self._collect_latency_verify_op_timings(block=bool(reset))
        dual_queue = self._dual_queue_prefetch_enabled()
        profile_flush_block = bool(reset) or not dual_queue
        self._poll_dual_queue_segment_timings(
            block=self._dual_queue_timing_flush_block(reset=bool(reset))
        )
        self._flush_pending_prefetch_metadata(block=profile_flush_block)
        self._wait_for_verify_boundary_prefetch_drain()
        with self._prefetch_profile_lock:
            out = {k: (int(v) if k.endswith("_count") else float(v)) for k, v in self._profile.items()}
            config = getattr(self, "config", None)
            effective_verify_buckets = sorted(
                {
                    int(value)
                    for value in (
                        getattr(self, "verify_graph_bs", None)
                        or getattr(
                            config,
                            "verify_cuda_graph_bucket_steps",
                            (),
                        )
                    )
                }
            )
            out["verify_cuda_graph_effective_buckets"] = effective_verify_buckets
            out["verify_cuda_graph_required_bucket"] = (
                int(getattr(config, "max_draft_tokens", 0)) + 1
                if bool(getattr(config, "enable_speculative", False))
                else 0
            )
            out["verify_cuda_graph_auto_complete"] = bool(
                getattr(config, "verify_cuda_graph_auto_complete", True)
            )
            verify_graph_hits = int(out.get("verify_graph_hit_count", 0))
            verify_graph_fallbacks = int(
                out.get("verify_graph_fallback_count", 0)
            )
            verify_graph_calls = verify_graph_hits + verify_graph_fallbacks
            out["verify_graph_hit_rate"] = (
                float(verify_graph_hits / verify_graph_calls)
                if verify_graph_calls > 0
                else 0.0
            )
            out["verify_length_buckets"] = {
                str(length): {
                    "call_count": int(values.get("call_count", 0.0)),
                    "forward_ms_avg": (
                        float(values.get("forward_ms_sum", 0.0)) / calls
                        if (calls := float(values.get("call_count", 0.0))) > 0.0
                        else 0.0
                    ),
                    "token_count_avg": (
                        float(values.get("token_count_sum", 0.0)) / calls
                        if calls > 0.0
                        else 0.0
                    ),
                    "graph_hit_rate": (
                        float(values.get("graph_hit_count", 0.0)) / calls
                        if calls > 0.0
                        else 0.0
                    ),
                    "active_per_layer_avg": (
                        float(values.get("active_per_layer_sum", 0.0)) / calls
                        if calls > 0.0
                        else 0.0
                    ),
                    "miss_per_layer_avg": (
                        float(values.get("miss_per_layer_sum", 0.0)) / calls
                        if calls > 0.0
                        else 0.0
                    ),
                }
                for length, values in sorted(self._verify_length_buckets.items())
            }
            out["nvtx_ranges_enabled"] = bool(
                getattr(self, "_nvtx_ranges_enabled", False)
            )
            out["verify_op_event_records"] = list(getattr(self, "_verify_op_event_records", []))
            out["draft_op_event_records"] = list(getattr(self, "_draft_op_event_records", []))
            metadata_by_step = getattr(self, "_verify_metadata_records_by_step", {})
            stream_ms_by_step = getattr(self, "_verify_stream_ms_by_step", {})
            verify_call_records: list[dict[str, object]] = []
            for record in getattr(self, "_verify_call_records", []):
                merged = dict(record)
                stream_ms = stream_ms_by_step.get(int(merged.get("step_id", -1)))
                merged["stream_ms_available"] = stream_ms is not None
                merged["stream_ms"] = float(stream_ms or 0.0)
                meta = metadata_by_step.get(int(merged.get("step_id", -1)))
                if meta:
                    for key, value in meta.items():
                        if isinstance(value, dict):
                            merged[key] = dict(value)
                        else:
                            merged[key] = float(value)
                    token_count = float(merged.get("token_count", 0.0) or 0.0)
                    routes = float(merged.get("metadata_cpu_routes_sum", 0.0) or 0.0)
                    experts = float(merged.get("metadata_realized_cpu_expert_count_sum", 0.0) or 0.0)
                    active = float(merged.get("metadata_pre_transfer_active_count_sum", 0.0) or 0.0)
                    layer_count = float(merged.get("metadata_layer_count", 0.0) or 0.0)
                    merged["metadata_available"] = True
                    merged["metadata_cpu_routes_per_token"] = routes / token_count if token_count > 0.0 else 0.0
                    merged["metadata_cpu_experts_per_token"] = experts / token_count if token_count > 0.0 else 0.0
                    merged["metadata_cpu_route_miss_ratio"] = routes / active if active > 0.0 else 0.0
                    merged["metadata_cpu_experts_per_layer"] = experts / layer_count if layer_count > 0.0 else 0.0
                    execution_layer_count = float(
                        merged.get("metadata_execution_layer_count", 0.0) or 0.0
                    )
                    execution_routes = float(
                        merged.get("metadata_execution_cpu_routes_sum", 0.0) or 0.0
                    )
                    execution_experts = float(
                        merged.get("metadata_execution_cpu_experts_sum", 0.0) or 0.0
                    )
                    merged["metadata_execution_available"] = bool(
                        execution_layer_count > 0.0
                    )
                    merged.setdefault("metadata_execution_layer_count", 0.0)
                    merged.setdefault("metadata_execution_active_routes_sum", 0.0)
                    merged.setdefault("metadata_execution_cpu_routes_sum", 0.0)
                    merged.setdefault("metadata_execution_cpu_experts_sum", 0.0)
                    merged["metadata_execution_cpu_routes_per_layer"] = (
                        execution_routes / execution_layer_count
                        if execution_layer_count > 0.0
                        else 0.0
                    )
                    merged["metadata_execution_cpu_experts_per_layer"] = (
                        execution_experts / execution_layer_count
                        if execution_layer_count > 0.0
                        else 0.0
                    )
                else:
                    merged["metadata_available"] = False
                    merged.setdefault("metadata_cpu_routes_sum", 0.0)
                    merged.setdefault("metadata_realized_cpu_expert_count_sum", 0.0)
                    merged.setdefault("metadata_pre_transfer_active_count_sum", 0.0)
                    merged.setdefault("metadata_cpu_routes_per_token", 0.0)
                    merged.setdefault("metadata_cpu_experts_per_token", 0.0)
                    merged.setdefault("metadata_cpu_route_miss_ratio", 0.0)
                    merged.setdefault("metadata_cpu_experts_per_layer", 0.0)
                    merged.setdefault("metadata_execution_layer_count", 0.0)
                    merged.setdefault("metadata_execution_active_routes_sum", 0.0)
                    merged.setdefault("metadata_execution_cpu_routes_sum", 0.0)
                    merged.setdefault("metadata_execution_cpu_experts_sum", 0.0)
                    merged.setdefault("metadata_execution_available", False)
                    merged.setdefault("metadata_execution_cpu_routes_per_layer", 0.0)
                    merged.setdefault("metadata_execution_cpu_experts_per_layer", 0.0)
                merged["padding_token_count"] = max(
                    0,
                    int(merged.get("bucket", 0) or 0)
                    - int(merged.get("token_count", 0) or 0),
                )
                verify_call_records.append(merged)
            out["verify_call_records"] = verify_call_records
        decode_count = int(self._profile.get("decode_count", 0))
        graph_hit_count = int(self._profile.get("graph_hit_count", 0))
        out["graph_hit_rate"] = float(graph_hit_count / decode_count) if decode_count > 0 else 0.0
        profile_count = float(self._profile.get("moe_profile_count", 0.0))
        if profile_count > 0:
            out["cpu_route_ratio"] = float(self._profile.get("cpu_route_ratio_sum", 0.0) / profile_count)
            out["cpu_weight_mass_ratio"] = float(self._profile.get("cpu_weight_mass_ratio_sum", 0.0) / profile_count)
            out["activated_expert_set_size"] = float(self._profile.get("activated_expert_set_size_sum", 0.0) / profile_count)
            out["realized_cpu_expert_count"] = float(self._profile.get("realized_cpu_expert_count_sum", 0.0) / profile_count)
            out["pre_transfer_cache_miss"] = float(self._profile.get("pre_transfer_cache_miss_sum", 0.0) / profile_count)
            out["pre_transfer_active_count"] = float(self._profile.get("pre_transfer_active_count_sum", 0.0) / profile_count)
        else:
            out["cpu_route_ratio"] = 0.0
            out["cpu_weight_mass_ratio"] = 0.0
            out["activated_expert_set_size"] = 0.0
            out["realized_cpu_expert_count"] = 0.0
            out["pre_transfer_cache_miss"] = 0.0
            out["pre_transfer_active_count"] = 0.0
        prefetch_runtime = getattr(self, "prefetch_runtime", None)
        if prefetch_runtime is not None:
            with self._prefetch_runtime_lock:
                out.update(prefetch_runtime.get_profile(reset=False))
        out["prefetch_async_enabled"] = bool(getattr(self, "_prefetch_async_enabled", False))
        out["prefetch_trace_events"] = list(getattr(self, "_prefetch_trace_events", []))
        worker_turnaround_ms = float(out.get("prefetch_async_worker_turnaround_ms", 0.0))
        exposed_ms = float(out.get("prefetch_async_buffer_reuse_wait_ms", 0.0)) + float(out.get("prefetch_async_drain_wait_ms", 0.0))
        out["prefetch_async_exposed_wait_ms"] = exposed_ms
        out["prefetch_async_hidden_ms"] = max(0.0, worker_turnaround_ms - exposed_ms)
        out["prefetch_async_hidden_ratio"] = float(out["prefetch_async_hidden_ms"] / worker_turnaround_ms) if worker_turnaround_ms > 0.0 else 0.0
        if bool(getattr(self, "_draft_perfect_trace_enabled", False)):
            self._flush_pending_prefetch_metadata(block=True)
            self._finalize_perfect_match_pending()
            perfect_profile = getattr(self, "_draft_perfect_profile", {})
            for key, value in perfect_profile.items():
                out[f"draft_perfect_{key}"] = float(value)
            checked = float(out.get("draft_perfect_checked_tokens", 0.0))
            route_total = float(out.get("draft_perfect_route_total", 0.0))
            coverage_total = float(out.get("draft_perfect_coverage_total", 0.0))
            pred_row_total = float(out.get("draft_perfect_pred_row_total", 0.0))
            input_row_total = float(out.get("draft_perfect_input_row_total", 0.0))
            followup_events = float(out.get("draft_perfect_followup_events", 0.0))
            out["draft_perfect_trace_enabled"] = True
            out["draft_perfect_refill_rejected_enabled"] = bool(
                getattr(self, "_draft_perfect_refill_rejected", False)
            )
            out["draft_perfect_token_rate"] = (
                float(out.get("draft_perfect_perfect_tokens", 0.0)) / checked
                if checked > 0.0 else 0.0
            )
            out["draft_perfect_route_miss_ratio"] = (
                float(out.get("draft_perfect_route_miss", 0.0)) / route_total
                if route_total > 0.0 else 0.0
            )
            out["draft_perfect_coverage_ratio"] = (
                float(out.get("draft_perfect_coverage_hit", 0.0)) / coverage_total
                if coverage_total > 0.0 else 0.0
            )
            out["draft_perfect_pred_row_match_ratio"] = (
                float(out.get("draft_perfect_pred_row_hit", 0.0)) / pred_row_total
                if pred_row_total > 0.0 else 0.0
            )
            out["draft_perfect_input_row_match_ratio"] = (
                float(out.get("draft_perfect_input_row_hit", 0.0)) / input_row_total
                if input_row_total > 0.0 else 0.0
            )
            out["draft_perfect_prefix_ge1_rate"] = (
                float(out.get("draft_perfect_prefix_ge1_events", 0.0)) / followup_events
                if followup_events > 0.0 else 0.0
            )
            out["draft_perfect_oracle_covered_token_rate"] = (
                float(out.get("draft_perfect_oracle_covered_tokens", 0.0)) / checked
                if checked > 0.0 else 0.0
            )
            out["draft_perfect_oracle_prefix_ge1_rate"] = (
                float(out.get("draft_perfect_oracle_prefix_ge1_events", 0.0)) / followup_events
                if followup_events > 0.0 else 0.0
            )
            out["draft_perfect_records"] = list(getattr(self, "_draft_perfect_records", []))
        if reset:
            with self._prefetch_profile_lock:
                self._profile.clear()
                self._prefetch_trace_events.clear()
                self._verify_op_event_records.clear()
                self._draft_op_event_records.clear()
                self._verify_call_records.clear()
                self._verify_length_buckets.clear()
                self._verify_metadata_records_by_step.clear()
                self._verify_stream_timing_events.clear()
                self._verify_stream_ms_by_step.clear()
                self._latency_cuda_timing_events.clear()
                self._latency_verify_op_pending.clear()
            if prefetch_runtime is not None:
                with self._prefetch_runtime_lock:
                    _ = prefetch_runtime.get_profile(reset=True)
        if bool(getattr(self, "_draft_perfect_trace_enabled", False)):
            self._draft_perfect_profile.clear()
            self._draft_perfect_records.clear()
            self._draft_perfect_pending = None
            self._draft_perfect_draft_meta_by_step.clear()
            pending = getattr(self, "_pending_prefetch_metadata", None)
            if pending is not None:
                pending.clear()
        return out

    def _poll_verify_layer_timing_events(self) -> None:
        self._ensure_prefetch_internal_state()
        pending = getattr(self, "_verify_layer_timing_events", [])
        if not pending:
            return
        remaining: list[tuple[int, torch.cuda.Event, torch.cuda.Event]] = []
        for layer_idx, start_event, end_event in pending:
            if not bool(end_event.query()):
                remaining.append((layer_idx, start_event, end_event))
                continue
            compute_ms = float(start_event.elapsed_time(end_event))
            prev = self._verify_layer_compute_ms_ema.get(layer_idx)
            self._verify_layer_compute_ms_ema[layer_idx] = compute_ms if prev is None else 0.8 * prev + 0.2 * compute_ms
            if self.profile_enabled and self.rank == 0:
                with self._prefetch_profile_lock:
                    self._profile["verify_layer_timing_sample_count"] += 1
                    self._profile["verify_layer_compute_ms_sample_sum"] += compute_ms
        self._verify_layer_timing_events = remaining

    def _start_dual_queue_segment_timing(self):
        force_timing = any(
            os.getenv(key, "").strip().lower() in {"1", "true", "yes", "y", "on"}
            for key in (
                "NANOVLLM_SEGMENT_CUDA_EVENT_TIMING",
                "NANOVLLM_VERIFY_SEGMENT_CUDA_EVENT_TIMING",
                "NANOVLLM_DRAFT_SEGMENT_CUDA_EVENT_TIMING",
            )
        )
        cost_timing = (getattr(self.config, "predictive_dynamic_budget", False)
                       or getattr(self, "_cost_calibrating", False))
        if not self._dual_queue_prefetch_enabled() and not force_timing and not cost_timing:
            return None
        if torch.cuda.is_available() and not torch.cuda.is_current_stream_capturing():
            event = torch.cuda.Event(enable_timing=True)
            event.record(torch.cuda.current_stream())
            return event
        return None

    def _end_dual_queue_segment_timing(self, phase: str, segment_id: int, start) -> None:
        if start is None:
            return
        if isinstance(start, torch.cuda.Event):
            end = torch.cuda.Event(enable_timing=True)
            end.record(torch.cuda.current_stream())
            row = (str(phase), int(segment_id), start, end)
            if (getattr(self.config, "predictive_dynamic_budget", False)
                    or getattr(self, "_cost_calibrating", False)):
                row += (int(getattr(self, "_prefetch_cost_timing_bucket", 1)),)
            self._dual_queue_segment_timing_events.append(row)
            if phase == "verify" and getattr(self.config, "predictive_adaptive_verify_budget", False):
                self.prefetch_runtime.mark_adaptive_verify_graph_end(end)
            return
        prefetch_runtime = getattr(self, "prefetch_runtime", None)
        if prefetch_runtime is not None:
            prefetch_runtime.record_segment_compute_ms(
                str(phase),
                int(segment_id),
                (perf_counter() - float(start)) * 1000.0,
            )

    def _poll_dual_queue_segment_timings(self, *, block: bool) -> None:
        pending = getattr(self, "_dual_queue_segment_timing_events", [])
        if not pending:
            return
        prefetch_runtime = getattr(self, "prefetch_runtime", None)
        remaining = []
        for row in pending:
            phase, segment_id, start, end = row[:4]
            if block:
                end.synchronize()
            elif not bool(end.query()):
                remaining.append(row)
                continue
            elapsed_ms = float(start.elapsed_time(end))
            record_segment_compute_ms = getattr(
                prefetch_runtime,
                "record_segment_compute_ms",
                None,
            )
            if record_segment_compute_ms is not None:
                record_segment_compute_ms(
                    phase,
                    segment_id,
                    elapsed_ms,
                    **({"bucket": row[4]} if len(row) > 4 else {}),
                )
            if self.profile_enabled and self.rank == 0:
                with self._prefetch_profile_lock:
                    self._profile[f"{phase}_segment_cuda_event_count"] = (
                        float(self._profile.get(f"{phase}_segment_cuda_event_count", 0.0)) + 1.0
                    )
                    self._profile[f"{phase}_segment_cuda_event_ms"] = (
                        float(self._profile.get(f"{phase}_segment_cuda_event_ms", 0.0)) + elapsed_ms
                    )
                    self._profile[f"{phase}_segment_{int(segment_id)}_cuda_event_ms"] = (
                        float(self._profile.get(f"{phase}_segment_{int(segment_id)}_cuda_event_ms", 0.0)) + elapsed_ms
                    )
        self._dual_queue_segment_timing_events = remaining

    def _latency_breakdown_enabled(self) -> bool:
        return os.getenv(
            "NANOVLLM_LATENCY_BREAKDOWN", ""
        ).strip().lower() in {"1", "true", "yes", "y", "on"}

    def _start_latency_cuda_timing(self):
        if (
            not self._latency_breakdown_enabled()
            or not torch.cuda.is_available()
            or torch.cuda.is_current_stream_capturing()
        ):
            return None
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record(torch.cuda.current_stream())
        return start, end

    def _finish_latency_cuda_timing(self, name: str, timing) -> None:
        if timing is None:
            return
        start, end = timing
        end.record(torch.cuda.current_stream())
        self._latency_cuda_timing_events.append(
            (str(name), start, end)
        )

    def _poll_latency_cuda_timings(self, *, block: bool) -> None:
        pending = getattr(self, "_latency_cuda_timing_events", [])
        if not pending:
            return
        remaining = []
        for name, start, end in pending:
            if block:
                end.synchronize()
            elif not bool(end.query()):
                remaining.append((name, start, end))
                continue
            elapsed_ms = float(start.elapsed_time(end))
            if self.profile_enabled and self.rank == 0:
                with self._prefetch_profile_lock:
                    self._profile[
                        f"latency_{name}_cuda_event_count"
                    ] += 1.0
                    self._profile[
                        f"latency_{name}_cuda_event_ms"
                    ] += elapsed_ms
        self._latency_cuda_timing_events = remaining

    def _collect_latency_verify_op_timings(self, *, block: bool) -> None:
        pending = getattr(self, "_latency_verify_op_pending", [])
        if not pending:
            return
        if block and torch.cuda.is_available():
            torch.cuda.synchronize()
        remaining: list[tuple[int, tuple[int, ...], int, int]] = []
        for bucket, segments, step_id, token_count in pending:
            try:
                for segment_id in segments:
                    self._collect_verify_op_event_timings(
                        bucket=int(bucket),
                        segment_id=int(segment_id),
                        step_id=int(step_id),
                        token_count=int(token_count),
                    )
            except RuntimeError:
                if not block:
                    remaining.append(
                        (bucket, segments, step_id, token_count)
                    )
                    continue
                raise
        self._latency_verify_op_pending = remaining

    def _verify_stream_timing_enabled(self) -> bool:
        return (
            torch.cuda.is_available()
            and (
                os.getenv("NANOVLLM_VERIFY_COST_MODEL_PROFILE", "").strip().lower()
                in {"1", "true", "yes", "y", "on"}
                or os.getenv("NANOVLLM_VERIFY_STREAM_EVENT_TIMING", "").strip().lower()
                in {"1", "true", "yes", "y", "on"}
            )
        )

    def _start_verify_stream_timing(self):
        if not self._verify_stream_timing_enabled():
            return None
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record(torch.cuda.current_stream())
        return start, end

    def _finish_verify_stream_timing(self, step_id: int, timing) -> None:
        if timing is None:
            return
        start, end = timing
        end.record(torch.cuda.current_stream())
        self._verify_stream_timing_events.append((int(step_id), start, end))

    def _poll_verify_stream_timings(self, *, block: bool) -> None:
        self._ensure_prefetch_internal_state()
        pending = getattr(self, "_verify_stream_timing_events", [])
        if not pending:
            return
        remaining = []
        for step_id, start, end in pending:
            if block:
                end.synchronize()
            elif not bool(end.query()):
                remaining.append((step_id, start, end))
                continue
            elapsed_ms = float(start.elapsed_time(end))
            self._verify_stream_ms_by_step[int(step_id)] = elapsed_ms
            if self.profile_enabled and self.rank == 0:
                with self._prefetch_profile_lock:
                    self._profile["verify_stream_event_count"] += 1.0
                    self._profile["verify_stream_event_ms"] += elapsed_ms
        self._verify_stream_timing_events = remaining

    def _collect_verify_op_event_timings(
        self,
        *,
        bucket: int,
        segment_id: int,
        step_id: int,
        token_count: int,
    ) -> None:
        from nanovllm.utils.verify_op_events import collect_verify_op_events, verify_op_event_enabled

        if not verify_op_event_enabled() or self.rank != 0:
            return
        rows = collect_verify_op_events(int(bucket), int(segment_id))
        if not rows:
            return
        with self._prefetch_profile_lock:
            for row in rows:
                label = str(row["label"])
                layer_idx = int(row["layer_idx"])
                elapsed_ms = float(row["elapsed_ms"])
                safe_label = "".join(ch if ch.isalnum() else "_" for ch in label)
                error = row.get("error")
                if error:
                    self._profile["verify_op_event_error_count"] += 1.0
                self._profile["verify_op_event_count"] += 1.0
                self._profile["verify_op_event_ms"] += elapsed_ms
                self._profile[f"verify_op_{safe_label}_count"] += 1.0
                self._profile[f"verify_op_{safe_label}_ms"] += elapsed_ms
                if layer_idx >= 0:
                    self._profile[f"verify_op_layer_{layer_idx}_{safe_label}_count"] += 1.0
                    self._profile[f"verify_op_layer_{layer_idx}_{safe_label}_ms"] += elapsed_ms
                self._verify_op_event_records.append(
                    {
                        "step_id": int(step_id),
                        "bucket": int(bucket),
                        "segment": int(segment_id),
                        "token_count": int(token_count),
                        "layer_idx": int(layer_idx),
                        "label": label,
                        "elapsed_ms": elapsed_ms,
                        "error": str(error or ""),
                    }
                )

    def _collect_draft_op_event_timings(
        self,
        *,
        bucket: int,
        segment_id: int,
        step_id: int,
        token_count: int,
    ) -> None:
        from nanovllm.utils.verify_op_events import collect_verify_op_events, draft_op_event_enabled

        if not draft_op_event_enabled() or self.rank != 0:
            return
        rows = collect_verify_op_events(int(bucket), int(segment_id), phase="draft")
        if not rows:
            return
        with self._prefetch_profile_lock:
            for row in rows:
                label = str(row["label"])
                layer_idx = int(row["layer_idx"])
                elapsed_ms = float(row["elapsed_ms"])
                safe_label = "".join(ch if ch.isalnum() else "_" for ch in label)
                error = row.get("error")
                if error:
                    self._profile["draft_op_event_error_count"] += 1.0
                self._profile["draft_op_event_count"] += 1.0
                self._profile["draft_op_event_ms"] += elapsed_ms
                self._profile[f"draft_op_{safe_label}_count"] += 1.0
                self._profile[f"draft_op_{safe_label}_ms"] += elapsed_ms
                if layer_idx >= 0:
                    self._profile[f"draft_op_layer_{layer_idx}_{safe_label}_count"] += 1.0
                    self._profile[f"draft_op_layer_{layer_idx}_{safe_label}_ms"] += elapsed_ms
                self._draft_op_event_records.append(
                    {
                        "step_id": int(step_id),
                        "bucket": int(bucket),
                        "segment": int(segment_id),
                        "token_count": int(token_count),
                        "layer_idx": int(layer_idx),
                        "label": label,
                        "elapsed_ms": elapsed_ms,
                        "error": str(error or ""),
                    }
                )

    def begin_dual_queue_calibration(self) -> None:
        prefetch_runtime = getattr(self, "prefetch_runtime", None)
        if isinstance(prefetch_runtime, DualQueuePrefetchRuntime):
            with self._prefetch_runtime_lock:
                prefetch_runtime.set_calibrating(True)

    def begin_predictive_cost_calibration(self):
        self._cost_calibrating = True
        runtime = getattr(self, "prefetch_runtime", None)
        if runtime is not None and hasattr(runtime, "calibrate_transfer_costs"):
            runtime._cost_calibrating = True
            return runtime.calibrate_transfer_costs()
        return {}

    def end_predictive_cost_calibration(self):
        self._flush_pending_prefetch_metadata(block=True)
        self._poll_dual_queue_segment_timings(block=True)
        self._cost_calibrating = False
        runtime = getattr(self, "prefetch_runtime", None)
        if runtime is not None and hasattr(runtime, "calibrated_cost_snapshot"):
            runtime.drain_direct_active_ready(step_id=int(getattr(self, "_prefetch_step_id", 0)))
            if getattr(self.config, "predictive_adaptive_verify_budget", False):
                runtime.poll_adaptive_verify_feedback(block=True)
            runtime._cost_calibrating = False
            return runtime.calibrated_cost_snapshot()
        return {}

    def finalize_dual_queue_calibration(self) -> dict[str, float | int]:
        prefetch_runtime = getattr(self, "prefetch_runtime", None)
        if not isinstance(prefetch_runtime, DualQueuePrefetchRuntime):
            return {}
        self._poll_dual_queue_segment_timings(block=True)
        with self._prefetch_runtime_lock:
            return prefetch_runtime.finalize_calibration()

    def _record_verify_layer_timing_start(self, layer_idx: int) -> None:
        self._ensure_prefetch_internal_state()
        if torch.cuda.is_available() and not torch.cuda.is_current_stream_capturing():
            start_event = torch.cuda.Event(enable_timing=True)
            start_event.record(torch.cuda.current_stream())
            self._verify_layer_active_timing[int(layer_idx)] = start_event
            return
        self._verify_layer_active_timing[int(layer_idx)] = perf_counter()

    def _record_verify_layer_timing_end(self, layer_idx: int) -> None:
        self._ensure_prefetch_internal_state()
        start = self._verify_layer_active_timing.pop(int(layer_idx), None)
        if start is None:
            return
        if isinstance(start, torch.cuda.Event):
            end_event = torch.cuda.Event(enable_timing=True)
            end_event.record(torch.cuda.current_stream())
            self._verify_layer_timing_events.append((int(layer_idx), start, end_event))
            return
        compute_ms = (perf_counter() - float(start)) * 1000.0
        prev = self._verify_layer_compute_ms_ema.get(int(layer_idx))
        self._verify_layer_compute_ms_ema[int(layer_idx)] = compute_ms if prev is None else 0.8 * prev + 0.2 * compute_ms

    def before_verify_layer(self, layer_idx: int) -> None:
        self._ensure_prefetch_internal_state()
        if not bool(getattr(self, "_verify_prefetch_active", False)):
            return

        prefetch_runtime = getattr(self, "prefetch_runtime", None)
        if prefetch_runtime is None:
            self._record_verify_layer_timing_start(layer_idx)
            return

        self._poll_verify_layer_timing_events()
        step_id = int(getattr(self, "_current_verify_prefetch_step_id", -1))
        # Predictive prefetcher: release this layer's single-round protection as
        # verify reaches it (guarded; legacy runtime has no such method -> no-op).
        on_verify_layer_start = getattr(prefetch_runtime, "on_verify_layer_start", None)
        if on_verify_layer_start is not None:
            with self._prefetch_runtime_lock:
                on_verify_layer_start(int(layer_idx))
        with self._prefetch_runtime_lock:
            prefetch_runtime.publish_direct_active_ready(step_id=step_id)
        target_layer_idx = int(layer_idx) + 1
        submitted = 0
        available_ms = 0.0
        if target_layer_idx in getattr(self, "layer_caches", {}):
            compute_ms = float(self._verify_layer_compute_ms_ema.get(int(layer_idx), 0.0))
            safety_ratio = float(getattr(self.config, "prefetch_verify_layer_safety_ratio", 0.8))
            min_compute_ms = float(getattr(self.config, "prefetch_verify_layer_min_compute_ms", 0.05))
            if compute_ms >= min_compute_ms:
                available_ms = compute_ms * safety_ratio
                with self._prefetch_runtime_lock:
                    submitted = prefetch_runtime.submit_verify_layer_prefetch(
                        step_id=step_id,
                        target_layer_idx=target_layer_idx,
                        available_ms=available_ms,
                    )

        if self.profile_enabled and self.rank == 0:
            with self._prefetch_profile_lock:
                self._profile["verify_layer_prefetch_hook_count"] += 1
                self._profile["verify_layer_prefetch_hook_available_ms"] += available_ms
                self._profile["verify_layer_prefetch_hook_submit_count"] += submitted

        self._record_verify_layer_timing_start(layer_idx)

    def after_verify_layer(self, layer_idx: int) -> None:
        self._record_verify_layer_timing_end(layer_idx)
