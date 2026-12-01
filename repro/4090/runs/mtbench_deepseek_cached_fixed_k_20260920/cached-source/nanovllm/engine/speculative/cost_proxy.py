"""Verify-cost route proxy for ModelRunner (mixin).

Extracted verbatim from engine/model_runner.py in the 2026-08 structural
refactor: v3 transfer-aware verify cost model loading, prediction from
draft routes, and round lifecycle used by the transfer_aware_step stop
policy.
"""
import importlib.metadata
import json
import os
from time import perf_counter

import torch

from nanovllm.engine.profiling import _cpu_model_name


class VerifyCostProxyMixin:
    def _logical_moe_layer_caches(self) -> dict[int, object]:
        """Return execution caches indexed by contiguous MoE-layer ordinal."""
        return {
            logical_idx: cache
            for logical_idx, (_, cache) in enumerate(
                sorted(self.layer_caches.items())
            )
        }

    def _configure_verify_cost_proxy(self) -> None:
        mode = str(
            getattr(self.config, "draft_tpot_verify_model_mode", "off")
        ).strip().lower()
        if self.rank != 0:
            return
        extractor = getattr(self, "_acceptance_extractor", None)
        if mode == "off":
            if bool(getattr(self.config, "transfer_aware_profile", False)):
                if extractor is None:
                    raise ValueError(
                        "transfer-aware profile requires the acceptance predictor "
                        "route recorder"
                    )
                extractor.original_route_readback_enabled = True
            return

        artifact_path = str(
            getattr(self.config, "draft_tpot_verify_model_path", "")
        )
        stop_rule = str(
            getattr(self.config, "draft_tpot_stop_rule", "")
        ).strip().lower()
        if stop_rule == "transfer_aware_step":
            with open(artifact_path, encoding="utf-8") as stream:
                artifact_header = json.load(stream)
            schema_version = int(artifact_header.get("schema_version", 1))
            if schema_version != 3:
                raise ValueError(
                    "transfer_aware_step cannot use a legacy v2 verify-cost artifact"
                )
            self._configure_transfer_aware_verify_model(
                artifact_path=artifact_path,
                mode=mode,
            )
            return
        from nanovllm.engine.speculative.verify_cost_model import (
            DraftRouteCostProxy,
            VerifyTimeCostModel,
        )

        model = VerifyTimeCostModel.load(
            artifact_path
        )
        hf_config = self.config.hf_config
        expected = (
            int(
                getattr(
                    hf_config,
                    "nanovllm_num_moe_layers",
                    hf_config.num_hidden_layers,
                )
            ),
            int(hf_config.num_experts),
            int(hf_config.num_experts_per_tok),
        )
        calibrated = (model.num_layers, model.num_experts, model.top_k)
        if calibrated != expected:
            raise ValueError(
                f"verify cost model shape {calibrated} does not match runtime {expected}"
            )
        if mode == "active" and not bool(model.artifact.get("accuracy_gate_passed")):
            raise ValueError("active verify cost model did not pass its accuracy gate")
        if mode == "active":
            acceptance_strategy = str(
                getattr(self.config, "acceptance_strategy", "greedy")
            ).strip().lower()
            is_sampling = acceptance_strategy in {
                "standard_sampling",
                "sampling",
                "spec_sampling",
            }
            if getattr(model, "protocol_adjustment", None) is not None:
                model.validate_protocol(acceptance_strategy=acceptance_strategy)
            deployment_field = (
                "sampling_deployment_validation"
                if is_sampling
                else "deployment_validation"
            )
            deployment = model.artifact.get(deployment_field, {})
            if not isinstance(deployment, dict) or not bool(deployment.get("passed")):
                raise ValueError(
                    "active verify cost model lacks a passing "
                    + ("sampling " if is_sampling else "")
                    + "shadow deployment validation"
                )
            if str(deployment.get("gate_version", "")) != "v2":
                raise ValueError(
                    "active verify cost model requires a v2 "
                    + ("sampling " if is_sampling else "")
                    + "shadow deployment gate"
                )
            validated_model_id = str(deployment.get("model_id", "") or "")
            if validated_model_id != str(model.model_id):
                raise ValueError(
                    "shadow deployment validation is not bound to the active "
                    f"model id: validated={validated_model_id!r} "
                    f"active={model.model_id!r}"
                )
            if (
                model.proxy_workload_model is None
                or not bool(model.artifact.get("proxy_workload_gate_passed"))
            ):
                raise ValueError(
                    "active verify cost model did not pass its causal workload "
                    "proxy gate"
                )
            if str(model.artifact.get("proxy_workload_gate_version", "")) != "v2":
                raise ValueError(
                    "active verify cost model requires a v2 causal workload proxy gate"
                )
            setattr(
                self.config,
                "draft_tpot_verify_model_sampling_validated",
                bool(is_sampling),
            )
            protocol_adjustment = (
                getattr(model, "protocol_adjustment", None) or {}
            )
            setattr(
                self.config,
                "draft_tpot_verify_model_temperature",
                protocol_adjustment.get("temperature"),
            )

        resolved_backend = str(getattr(self.config, "kt_direct_backend", "auto"))
        resolved_threads = int(getattr(self.config, "kt_num_threads", 0))
        for layer in getattr(getattr(self.model, "model", None), "layers", []):
            backend = getattr(getattr(layer, "mlp", None), "cpu_backend", None)
            if backend is None:
                continue
            resolved_backend = str(
                getattr(backend, "kt_selected_backend", resolved_backend)
            )
            runtime = getattr(backend, "runtime", None)
            resolved_threads = int(
                getattr(runtime, "kt_num_threads", resolved_threads)
            )
            break
        try:
            kt_version = importlib.metadata.version("kt-kernel")
        except importlib.metadata.PackageNotFoundError:
            kt_version = "unknown"
        model.validate_fingerprint(
            {
                "cpu_model": _cpu_model_name(),
                "gpu_model": torch.cuda.get_device_name(torch.cuda.current_device()),
                "kt_kernel_version": kt_version,
                "kt_num_threads": resolved_threads,
                "kt_backend": resolved_backend,
            }
        )
        self._verify_cost_model = model
        self._verify_cost_proxy = DraftRouteCostProxy(model)
        self._verify_cost_schema_version = int(
            model.artifact.get("schema_version", 1)
        )
        self._verify_cost_cache_masks = tuple(
            (int(layer_idx), cache.cached_expert_mask_host)
            for layer_idx, cache in getattr(self, "layer_caches", {}).items()
            if hasattr(cache, "cached_expert_mask_host")
        )
        extractor = getattr(self, "_acceptance_extractor", None)
        if extractor is not None:
            extractor.original_route_readback_enabled = (
                mode == "shadow"
                or str(getattr(self.config, "draft_stop_policy", "none"))
                .strip()
                .lower()
                == "tpot"
            )

    def _configure_transfer_aware_verify_model(
        self,
        *,
        artifact_path: str,
        mode: str,
    ) -> None:
        from nanovllm.engine.speculative.transfer_aware_cost_model import (
            TransferAwareVerifyCostModel,
            bind_runtime_cache_host_matrices,
        )

        model = TransferAwareVerifyCostModel.load(artifact_path)
        hf_config = self.config.hf_config
        expected = (
            int(
                getattr(
                    hf_config,
                    "nanovllm_num_moe_layers",
                    hf_config.num_hidden_layers,
                )
            ),
            int(hf_config.num_experts),
            int(hf_config.num_experts_per_tok),
        )
        calibrated = (model.num_layers, model.num_experts, model.top_k)
        if calibrated != expected:
            raise ValueError(
                f"v3 verify model shape {calibrated} does not match runtime {expected}"
            )
        if mode == "active" and str(
            getattr(self.config, "draft_tpot_stop_rule", "")
        ).strip().lower() != "transfer_aware_step":
            raise ValueError(
                "a v3 active verify model requires transfer_aware_step"
            )

        slot_counts = [
            int(getattr(cache, "num_slots", len(getattr(cache, "slot_to_expert", ()))))
            for cache in self.layer_caches.values()
        ]
        cache_ratio = (
            float(sum(slot_counts))
            / float(max(1, len(slot_counts) * model.num_experts))
            if slot_counts
            else float(getattr(self.config, "heterogeneous_slots_per_layer", 0))
            / float(max(1, model.num_experts))
        )
        protocol = model.artifact.get("protocol", {})
        temperature = (
            protocol.get("temperature")
            if isinstance(protocol, dict)
            else None
        )
        model.validate_runtime(
            {
                "batch_size": int(getattr(self.config, "max_num_seqs", 1)),
                "acceptance_strategy": str(
                    getattr(self.config, "acceptance_strategy", "")
                ).strip().lower(),
                # Per-request temperature is checked in SpeculativeEngine before
                # the first draft. Bind the expected value here.
                "temperature": temperature,
                "cache_ratio": cache_ratio,
                "max_draft_tokens": int(self.config.max_draft_tokens),
                "prefetch_runtime_kind": str(
                    getattr(self.config, "prefetch_runtime_kind", "")
                ),
                "buckets": tuple(
                    int(value)
                    for value in self.config.verify_cuda_graph_bucket_steps
                ),
            }
        )

        resolved_backend = str(getattr(self.config, "kt_direct_backend", "auto"))
        resolved_threads = int(getattr(self.config, "kt_num_threads", 0))
        for layer in getattr(getattr(self.model, "model", None), "layers", []):
            backend = getattr(getattr(layer, "mlp", None), "cpu_backend", None)
            if backend is None:
                continue
            resolved_backend = str(
                getattr(backend, "kt_selected_backend", resolved_backend)
            )
            runtime = getattr(backend, "runtime", None)
            resolved_threads = int(
                getattr(runtime, "kt_num_threads", resolved_threads)
            )
            break
        try:
            kt_version = importlib.metadata.version("kt-kernel")
        except importlib.metadata.PackageNotFoundError:
            kt_version = "unknown"
        model.validate_fingerprint(
            {
                "cpu_model": _cpu_model_name(),
                "gpu_model": torch.cuda.get_device_name(
                    torch.cuda.current_device()
                ),
                "kt_kernel_version": kt_version,
                "kt_num_threads": resolved_threads,
                "kt_backend": resolved_backend,
            }
        )
        self._verify_cost_model = model
        # Cost artifacts use contiguous MoE rows.  Most supported models have
        # an MoE block at every physical layer, while DeepSeek-V2 starts with a
        # dense layer and therefore has physical cache keys 1..26 for rows
        # 0..25.  Keep execution keys untouched and expose a cost-model view.
        self._verify_cost_layer_caches = self._logical_moe_layer_caches()
        self._verify_cost_cache_host_matrices = (
            bind_runtime_cache_host_matrices(
                layer_caches=self._verify_cost_layer_caches,
                num_layers=model.num_layers,
                num_experts=model.num_experts,
            )
        )
        # This marker also enables the already-compact original-route D2H slice.
        self._verify_cost_proxy = model.demand
        self._verify_cost_schema_version = 3
        extractor = getattr(self, "_acceptance_extractor", None)
        if extractor is None:
            raise ValueError(
                "v3 verify model requires the acceptance predictor route recorder"
            )
        extractor.original_route_readback_enabled = True
        acceptance_strategy = str(
            getattr(self.config, "acceptance_strategy", "")
        ).strip().lower()
        setattr(
            self.config,
            "draft_tpot_verify_model_sampling_validated",
            acceptance_strategy
            in {"standard_sampling", "sampling", "spec_sampling"},
        )
        setattr(
            self.config,
            "draft_tpot_verify_model_temperature",
            temperature,
        )

    def _predict_verify_cost_from_draft_routes(
        self,
        *,
        seq_count: int,
        original_routes=None,
        reset_round: bool = False,
        predict: bool = True,
        lookahead_logical_tokens: int | None = None,
        next_draft_ms: float | None = None,
    ) -> dict[str, object] | None:
        if int(getattr(self, "_verify_cost_schema_version", 0)) == 3:
            return self._predict_transfer_aware_verify_cost(
                seq_count=seq_count,
                original_routes=original_routes,
                reset_round=reset_round,
                predict=predict,
                next_draft_ms=next_draft_ms,
            )
        proxy = getattr(self, "_verify_cost_proxy", None)
        model = getattr(self, "_verify_cost_model", None)
        if proxy is None or model is None:
            return None
        profile_proxy = bool(self.profile_enabled and self.rank == 0)
        total_t0 = perf_counter() if profile_proxy else 0.0
        observe_t0 = perf_counter() if profile_proxy else 0.0
        if reset_round or not bool(getattr(self, "_verify_cost_round_active", False)):
            proxy.reset()
            self._verify_cost_round_active = True
            self._verify_cost_latest_prediction = None
        if original_routes is not None:
            proxy.observe(original_routes)
        observe_ms = (
            (perf_counter() - observe_t0) * 1000.0 if profile_proxy else 0.0
        )
        if not predict:
            if profile_proxy:
                with self._prefetch_profile_lock:
                    self._profile["verify_cost_route_observe_only_count"] += 1.0
                    self._profile["verify_cost_route_observe_only_ms"] += observe_ms
            return None
        logical_tokens = int(proxy.known_rows) + int(seq_count)
        if bool(getattr(self.config, "verify_cuda_graph", False)):
            bucket = int(self._select_verify_bucket(logical_tokens))
        else:
            bucket = logical_tokens
        cache_t0 = perf_counter() if profile_proxy else 0.0
        ready_direct_active = 0
        ready_experts: list[tuple[int, int]] = []
        prefetch_runtime = getattr(self, "prefetch_runtime", None)
        if prefetch_runtime is not None:
            with self._prefetch_runtime_lock:
                for ticket in getattr(prefetch_runtime, "inflight", {}).values():
                    if not bool(getattr(ticket, "direct_active", False)):
                        continue
                    ready = bool(getattr(ticket, "ready", False))
                    ready_event = getattr(ticket, "ready_event", None)
                    if not ready and ready_event is not None:
                        ready = bool(ready_event.query())
                    if not ready:
                        continue
                    layer_idx = int(ticket.layer_idx)
                    ready_experts.append((layer_idx, int(ticket.expert_idx)))
                    ready_direct_active += 1
                uncached_mask = proxy.build_uncached_mask_from_host_masks(
                    getattr(self, "_verify_cost_cache_masks", ()),
                    additional_cached_experts=ready_experts,
                )
        else:
            uncached_mask = proxy.build_uncached_mask_from_host_masks(
                getattr(self, "_verify_cost_cache_masks", ()),
            )
        cached_expert_count = int(uncached_mask.size - uncached_mask.sum())
        cache_ms = (
            (perf_counter() - cache_t0) * 1000.0 if profile_proxy else 0.0
        )
        estimate_t0 = perf_counter() if profile_proxy else 0.0
        estimate = proxy.estimate_summary(
            bucket=bucket,
            logical_tokens=logical_tokens,
            uncached_mask=uncached_mask,
        )
        estimate_ms = (
            (perf_counter() - estimate_t0) * 1000.0 if profile_proxy else 0.0
        )
        prediction_t0 = perf_counter() if profile_proxy else 0.0
        prediction = model.predict_proxy_summary(
            estimate,
            cached_expert_count=cached_expert_count,
            ready_direct_active_experts=ready_direct_active,
        )
        prediction_ms = (
            (perf_counter() - prediction_t0) * 1000.0 if profile_proxy else 0.0
        )
        result: dict[str, object] = {
            "verify_cost_model_id": str(model.model_id),
            "verify_cost_prediction_ms": float(prediction.total_ms),
            "verify_cost_fixed_ms": float(prediction.fixed_ms),
            "verify_cost_exposed_cpu_ms": float(prediction.exposed_cpu_ms),
            "verify_cost_error_p90_ms": float(prediction.error_p90_ms),
            "verify_cost_bucket": int(estimate.bucket),
            "verify_cost_logical_tokens": int(estimate.logical_tokens),
            "verify_cost_known_rows": int(estimate.known_rows),
            "verify_cost_unknown_rows": int(estimate.unknown_rows),
            "verify_cost_known_cpu_routes": float(estimate.known_cpu_routes),
            "verify_cost_prior_cpu_routes": float(estimate.prior_cpu_routes),
            "verify_cost_cpu_routes": float(prediction.estimated_cpu_routes),
            "verify_cost_cpu_experts": float(prediction.estimated_cpu_experts),
            "verify_cost_proxy_cpu_routes": float(estimate.proxy_cpu_routes),
            "verify_cost_proxy_cpu_experts": float(estimate.proxy_cpu_experts),
            "verify_cost_cached_expert_count": int(cached_expert_count),
            "verify_cost_ready_direct_active_experts": int(ready_direct_active),
        }
        lookahead_t0 = perf_counter() if profile_proxy else 0.0
        current_logical_tokens = int(proxy.known_rows) + int(seq_count)
        if lookahead_logical_tokens is None:
            lookahead_logical_tokens = current_logical_tokens + int(seq_count)
        else:
            lookahead_logical_tokens = int(lookahead_logical_tokens)
            if lookahead_logical_tokens <= current_logical_tokens:
                raise ValueError(
                    "verify-cost lookahead target must be beyond the current "
                    f"logical length: current={current_logical_tokens} "
                    f"target={lookahead_logical_tokens}"
                )
        if lookahead_logical_tokens <= max(model.buckets, default=0):
            lookahead_bucket = (
                int(self._select_verify_bucket(lookahead_logical_tokens))
                if bool(getattr(self.config, "verify_cuda_graph", False))
                else lookahead_logical_tokens
            )
            lookahead_estimate = proxy.estimate_summary(
                bucket=lookahead_bucket,
                logical_tokens=lookahead_logical_tokens,
                uncached_mask=uncached_mask,
            )
            lookahead_prediction = model.predict_proxy_summary(
                lookahead_estimate,
                cached_expert_count=cached_expert_count,
                ready_direct_active_experts=ready_direct_active,
            )
            result.update(
                {
                    "verify_cost_lookahead_prediction_ms": float(
                        lookahead_prediction.total_ms
                    ),
                    "verify_cost_lookahead_bucket": int(lookahead_bucket),
                    "verify_cost_lookahead_logical_tokens": int(
                        lookahead_logical_tokens
                    ),
                    "verify_cost_lookahead_cpu_routes": float(
                        lookahead_prediction.estimated_cpu_routes
                    ),
                    "verify_cost_lookahead_cpu_experts": float(
                        lookahead_prediction.estimated_cpu_experts
                    ),
                }
            )
        lookahead_ms = (
            (perf_counter() - lookahead_t0) * 1000.0 if profile_proxy else 0.0
        )
        if profile_proxy:
            result["verify_cost_layer_proxy_cpu_routes"] = [
                float(value)
                for value in estimate.layer_route_counts.sum(axis=1)
            ]
            result["verify_cost_layer_proxy_cpu_experts"] = [
                float(value)
                for value in estimate.layer_route_counts.clip(0.0, 1.0).sum(axis=1)
            ]
        if profile_proxy:
            total_ms = (perf_counter() - total_t0) * 1000.0
            result.update(
                {
                    "verify_cost_runtime_route_observe_ms": observe_ms,
                    "verify_cost_runtime_cache_snapshot_ms": cache_ms,
                    "verify_cost_runtime_current_estimate_ms": estimate_ms,
                    "verify_cost_runtime_model_predict_ms": prediction_ms,
                    "verify_cost_runtime_lookahead_ms": lookahead_ms,
                    "verify_cost_runtime_total_ms": total_ms,
                }
            )
        self._verify_cost_latest_prediction = dict(result)
        if profile_proxy:
            with self._prefetch_profile_lock:
                self._profile["verify_cost_proxy_prediction_count"] += 1.0
                self._profile["verify_cost_proxy_prediction_ms_sum"] += float(
                    prediction.total_ms
                )
                self._profile["verify_cost_route_observe_ms"] += observe_ms
                self._profile["verify_cost_cache_snapshot_ms"] += cache_ms
                self._profile["verify_cost_current_estimate_ms"] += estimate_ms
                self._profile["verify_cost_model_predict_ms"] += prediction_ms
                self._profile["verify_cost_lookahead_ms"] += lookahead_ms
                self._profile["verify_cost_proxy_total_ms"] += total_ms
        return result

    def _predict_transfer_aware_verify_cost(
        self,
        *,
        seq_count: int,
        original_routes=None,
        reset_round: bool = False,
        predict: bool = True,
        next_draft_ms: float | None = None,
    ) -> dict[str, object] | None:
        from nanovllm.engine.speculative.transfer_aware_cost_model import (
            prediction_to_runtime_dict,
            snapshot_runtime_state,
        )

        model = getattr(self, "_verify_cost_model", None)
        if model is None:
            return None
        profile_proxy = bool(self.profile_enabled and self.rank == 0)
        total_t0 = perf_counter() if profile_proxy else 0.0
        if reset_round or not bool(getattr(self, "_verify_cost_round_active", False)):
            model.reset()
            self._verify_cost_round_active = True
            self._verify_cost_latest_prediction = None
            self._transfer_aware_profile_routes.clear()
        if original_routes is not None:
            model.observe(original_routes)
            if bool(getattr(self.config, "transfer_aware_profile", False)):
                self._transfer_aware_profile_routes.append(
                    original_routes.astype("int16", copy=True).tolist()
                )
        if not predict:
            if profile_proxy:
                with self._prefetch_profile_lock:
                    self._profile[
                        "verify_cost_route_observe_only_count"
                    ] += 1.0
            return None

        snapshot_t0 = perf_counter() if profile_proxy else 0.0
        prefetch_runtime = getattr(self, "prefetch_runtime", None)
        snapshot_scratch = getattr(
            self, "_verify_cost_snapshot_scratch", None
        )
        cache_host = getattr(
            self, "_verify_cost_cache_host_matrices", None
        )
        cache_strategy = str(
            getattr(self.config, "cache_strategy", "lru")
        ).strip().lower()
        access_host = (
            cache_host.access_count
            if cache_host is not None
            and cache_strategy
            in {"lfu", "lfu_rankguard", "lfu_rankguard_online"}
            else (
                None
                if cache_host is None
                else cache_host.last_access
            )
        )
        resident_host = (
            None if cache_host is None else cache_host.resident
        )
        slot_counts_host = (
            None if cache_host is None else cache_host.slot_counts
        )
        if prefetch_runtime is not None:
            with self._prefetch_runtime_lock:
                state = snapshot_runtime_state(
                    layer_caches=getattr(
                        self, "_verify_cost_layer_caches", self.layer_caches
                    ),
                    prefetch_runtime=prefetch_runtime,
                    num_layers=model.num_layers,
                    num_experts=model.num_experts,
                    transfer_ms=model.simulator.transfer_ms,
                    materialize_layers=False,
                    array_scratch=snapshot_scratch,
                    resident_host_matrix=resident_host,
                    access_host_matrix=access_host,
                    slot_counts_host=slot_counts_host,
                )
        else:
            state = snapshot_runtime_state(
                layer_caches=getattr(
                    self, "_verify_cost_layer_caches", self.layer_caches
                ),
                prefetch_runtime=None,
                num_layers=model.num_layers,
                num_experts=model.num_experts,
                transfer_ms=model.simulator.transfer_ms,
                materialize_layers=False,
                array_scratch=snapshot_scratch,
                resident_host_matrix=resident_host,
                access_host_matrix=access_host,
                slot_counts_host=slot_counts_host,
            )
        self._verify_cost_snapshot_scratch = state.array_state
        snapshot_ms = (
            (perf_counter() - snapshot_t0) * 1000.0 if profile_proxy else 0.0
        )
        logical_tokens = int(model.demand.known_rows) + int(seq_count)
        try:
            current, next_prediction = model.predict_pair(
                state=state,
                logical_tokens=logical_tokens,
                vpb=int(
                    getattr(
                        self.config,
                        "verify_prefetch_max_per_boundary",
                        0,
                    )
                ),
                next_draft_ms=float(
                    next_draft_ms
                    if next_draft_ms is not None
                    else getattr(self.config, "draft_tpot_td_ms", 19.0)
                ),
            )
        except (KeyError, ValueError, IndexError) as error:
            # A transient/incomplete state must never trigger an early stop.
            result = {
                "verify_cost_schema_version": 3,
                "verify_cost_model_id": str(model.model_id),
                "verify_cost_state_complete": False,
            }
            if profile_proxy:
                result["verify_cost_fail_open_reason"] = (
                    f"{type(error).__name__}: {error}"
                )
                with self._prefetch_profile_lock:
                    self._profile[
                        "verify_cost_transfer_aware_fail_open_count"
                    ] += 1.0
            self._verify_cost_latest_prediction = dict(result)
            return result
        result = prediction_to_runtime_dict(model, current, next_prediction)
        result["verify_cost_known_rows"] = int(model.demand.known_rows)
        if profile_proxy:
            result.update(
                {
                    "verify_cost_runtime_cache_snapshot_ms": snapshot_ms,
                    "verify_cost_runtime_total_ms": (
                        perf_counter() - total_t0
                    )
                    * 1000.0,
                }
            )
            if bool(
                getattr(self.config, "transfer_aware_profile", False)
            ) or str(
                getattr(self.config, "perf_profile_level", "basic")
            ).strip().lower() == "detailed":
                result.update(
                    {
                        "verify_cost_segment_workloads": [
                        {
                            "segment_id": segment.segment_id,
                            "first_layer": segment.first_layer,
                            "last_layer": segment.last_layer,
                            "cpu_experts": segment.cpu_experts,
                            "cpu_routes": segment.cpu_routes,
                            "max_layer_experts": segment.max_layer_experts,
                            "transfer_submits": segment.transfer_submits,
                        }
                        for segment in current.segments
                        ],
                        "verify_cost_lookahead_segment_workloads": [
                        {
                            "segment_id": segment.segment_id,
                            "first_layer": segment.first_layer,
                            "last_layer": segment.last_layer,
                            "cpu_experts": segment.cpu_experts,
                            "cpu_routes": segment.cpu_routes,
                            "max_layer_experts": segment.max_layer_experts,
                            "transfer_submits": segment.transfer_submits,
                        }
                        for segment in next_prediction.segments
                        ],
                    }
                )
            with self._prefetch_profile_lock:
                self._profile["verify_cost_proxy_prediction_count"] += 1.0
                self._profile["verify_cost_cache_snapshot_ms"] += snapshot_ms
                self._profile["verify_cost_proxy_total_ms"] += float(
                    result["verify_cost_runtime_total_ms"]
                )
        self._verify_cost_latest_prediction = dict(result)
        return result

    def start_verify_cost_round(
        self,
        seq_count: int,
        predict: bool = True,
    ) -> dict[str, object] | None:
        """Predict the no-draft verify baseline before the first draft call."""
        if (
            getattr(self, "_verify_cost_model", None) is None
            and bool(getattr(self.config, "transfer_aware_profile", False))
        ):
            self._transfer_aware_profile_routes.clear()
            self._verify_cost_round_active = True
            return None
        return self._predict_verify_cost_from_draft_routes(
            seq_count=int(seq_count),
            reset_round=True,
            predict=bool(predict),
        )
