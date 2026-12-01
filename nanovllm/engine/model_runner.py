import pickle
import os
import json
import importlib.metadata
import threading
from collections import defaultdict
from queue import Queue
from time import perf_counter
import torch
import torch.nn.functional as F
import torch.distributed as dist
from multiprocessing.synchronize import Event
from multiprocessing.shared_memory import SharedMemory

from nanovllm.config import Config
from nanovllm.utils.cuda_readback import readback_list
from nanovllm.engine.sequence import Sequence
from nanovllm.models import DeepseekV2ForCausalLM, Qwen3ForCausalLM, Qwen3MoeForCausalLM
from nanovllm.layers.sampler import Sampler
from nanovllm.scheduling.draft_scheduler import create_draft_scheduler
from nanovllm.scheduling.cache_strategy import LFURankGuardStrategy, create_cache_strategy
from nanovllm.scheduling.prefetch_strategy import create_prefetch_strategy
from nanovllm.scheduling.draft_reroute import SIMILARITY_REPLACE
from nanovllm.scheduling.draft_reroute_profile import (
    load_draft_reroute_profile,
    seed_lfu_rank_guard_from_profile,
)
from nanovllm.expert.placement import (
    apply_verify_cache_fill_no_cpu_policy_ids,
    apply_verify_cache_fill_policy,
    collect_cache_fill_no_cpu_expert_ids,
)
from nanovllm.expert.cpu_weights import ExpertTensor, NumaShardedExpertTensor
from nanovllm.expert.prefetcher import (
    DualQueuePrefetchRuntime,
    PredictivePrefetchRuntime,
    PrefetchRuntime,
)
from nanovllm.expert.runtime_meta import ModelRuntimeMetaRecorder
from nanovllm.utils.context import set_context, get_context, reset_context
from nanovllm.utils.loader import load_model
from nanovllm.utils.heterogeneous_loader import HeterogeneousModelLoader
from nanovllm.layers.fuse_moe.heterogeneous import (
    GpuFallbackStagingWorkspace,
    GpuFallbackWorkspace,
)


def _create_cache_strategy_from_config(config: Config):
    if str(config.cache_strategy).strip().lower() in {"lfu_rankguard", "lfu_rankguard_online"}:
        return create_cache_strategy(
            config.cache_strategy,
            num_experts=int(getattr(config.hf_config, "num_experts", 128)),
            protect_threshold=float(getattr(config, "rank_guard_threshold", 0.15)),
            ema_alpha=float(getattr(config, "rank_guard_ema_alpha", 0.95)),
        )
    return create_cache_strategy(config.cache_strategy)


def _create_gpu_fallback_workspace(
    cpu_expert_pool: dict[int, dict[int, dict[str, ExpertTensor]]],
    hf_config,
) -> GpuFallbackWorkspace | None:
    """Create a single shared GPU fallback workspace sized for all experts."""
    if not cpu_expert_pool:
        return None
    first_layer_pool = next(iter(cpu_expert_pool.values()))
    if not first_layer_pool:
        return None
    sample = next(iter(first_layer_pool.values()))
    gate_up_shape = tuple(sample["gate_up"].shape)
    down_shape = tuple(sample["down"].shape)
    num_experts = getattr(hf_config, "num_experts", 0)
    if num_experts <= 0 and hasattr(hf_config, "num_experts_per_tok"):
        num_experts = len(first_layer_pool)
    if num_experts <= 0:
        num_experts = len(first_layer_pool)
    return GpuFallbackWorkspace(
        max_experts=num_experts,
        gate_up_shape=gate_up_shape,
        down_shape=down_shape,
        device=torch.device("cuda"),
        dtype=hf_config.torch_dtype,
    )


def _create_gpu_fallback_staging_workspace(
    cpu_expert_pool: dict[int, dict[int, dict[str, ExpertTensor]]],
    hf_config,
) -> GpuFallbackStagingWorkspace | None:
    """Allocate one shape-derived expert buffer for rare large-batch fallback."""
    gate_up_shapes: list[tuple[int, ...]] = []
    down_shapes: list[tuple[int, ...]] = []
    for layer_pool in cpu_expert_pool.values():
        for params in layer_pool.values():
            gate_up = params.get("gate_up")
            down = params.get("down")
            if isinstance(
                gate_up, (torch.Tensor, NumaShardedExpertTensor)
            ) and isinstance(down, (torch.Tensor, NumaShardedExpertTensor)):
                gate_up_shapes.append(tuple(int(value) for value in gate_up.shape))
                down_shapes.append(tuple(int(value) for value in down.shape))
    if not gate_up_shapes or not down_shapes:
        return None

    def maximum_shape(shapes: list[tuple[int, ...]]) -> tuple[int, ...]:
        rank = len(shapes[0])
        if any(len(shape) != rank for shape in shapes):
            raise ValueError(f"fallback expert tensor ranks differ: {shapes}")
        return tuple(max(shape[dim] for shape in shapes) for dim in range(rank))

    return GpuFallbackStagingWorkspace(
        gate_up_shape=maximum_shape(gate_up_shapes),
        down_shape=maximum_shape(down_shapes),
        device=torch.device("cuda"),
        dtype=hf_config.torch_dtype,
    )


def _gpu_fallback_runtime_reserve_bytes(
    cpu_expert_pool: dict[int, dict[int, dict[str, ExpertTensor]]],
    *,
    cpu_expert_execution_enabled: bool,
    gpu_fallback_workspace: GpuFallbackWorkspace | None,
) -> int:
    """Return transient device bytes needed by the legacy expert fallback.

    A CPU backend can decline an unsupported route shape at runtime.  Without
    a persistent GPU workspace, that path copies one expert's gate/up and down
    tensors to CUDA and keeps both alive for the two projections.  Size the
    reserve from the loaded tensors so it follows model shape and dtype.
    """
    if not cpu_expert_execution_enabled or gpu_fallback_workspace is not None:
        return 0
    reserve_bytes = 0
    for layer_pool in cpu_expert_pool.values():
        for params in layer_pool.values():
            weights = (params.get("gate_up"), params.get("down"))
            if not all(
                isinstance(weight, (torch.Tensor, NumaShardedExpertTensor))
                for weight in weights
            ):
                continue
            reserve_bytes = max(
                reserve_bytes,
                sum(weight.numel() * weight.element_size() for weight in weights),
            )
    return reserve_bytes


def _prefetch_runtime_reserve_bytes(
    cpu_expert_pool: dict[int, dict[int, dict[str, ExpertTensor]]],
    *,
    prefetch_enabled: bool,
    staging_slots_per_layer: int,
    max_inflight: int,
    segment_direct_active_mode: str = "off",
) -> int:
    """Reserve transient direct-active copies before sizing the KV cache.

    A zero-staging deferred prefetch allocates one private device expert per
    in-flight ticket so an earlier CUDA graph can keep reading the evicted
    slot. These allocations happen after KV sizing and must therefore be
    reserved here. All-segment-safe direct writes allocate no private copy.
    """
    if (not prefetch_enabled or int(staging_slots_per_layer) > 0
            or int(max_inflight) <= 0 or segment_direct_active_mode == "all"):
        return 0
    expert_bytes = 0
    expert_count = 0
    for layer_pool in cpu_expert_pool.values():
        expert_count += len(layer_pool)
        for params in layer_pool.values():
            weights = (params.get("gate_up"), params.get("down"))
            if not all(
                isinstance(weight, (torch.Tensor, NumaShardedExpertTensor))
                for weight in weights
            ):
                continue
            expert_bytes = max(
                expert_bytes,
                sum(weight.numel() * weight.element_size() for weight in weights),
            )
    return expert_bytes * min(int(max_inflight), expert_count)


def _kv_cache_block_budget(
    available_bytes: int,
    block_bytes: int,
    runtime_reserve_bytes: int,
    preallocated_guard_bytes: int = 0,
) -> tuple[int, int, int]:
    """Return usable, raw, and explicitly reserved KV block counts.

    ``available_bytes`` already reflects persistent allocations.  A small
    preallocated staging buffer can nevertheless fit entirely in the division
    remainder and leave the same raw block count.  Round its guard separately
    so it cannot silently consume the post-sizing runtime reserve.
    """
    if block_bytes <= 0:
        raise ValueError(f"block_bytes must be positive, got {block_bytes}")
    raw_blocks = max(0, int(available_bytes)) // int(block_bytes)
    reserve_bytes = max(0, int(runtime_reserve_bytes))
    guard_bytes = max(0, int(preallocated_guard_bytes))
    reserve_blocks = (
        (reserve_bytes + block_bytes - 1) // block_bytes
        + (guard_bytes + block_bytes - 1) // block_bytes
    )
    return max(0, raw_blocks - reserve_blocks), raw_blocks, reserve_blocks


from nanovllm.engine.prefetch_wiring import PrefetchWiringMixin
from nanovllm.engine.speculative.cost_proxy import VerifyCostProxyMixin
from nanovllm.engine.profiling import (
    ProfilingMixin,
    _cpu_model_name,
    _export_torch_profile_summary,
    nvtx_range,
)
from nanovllm.engine.execution.cudagraph.decode import DecodeGraphMixin
from nanovllm.engine.execution.cudagraph.draft import DraftGraphMixin
from nanovllm.engine.execution.cudagraph.verify import VerifyGraphMixin


class ModelRunner(PrefetchWiringMixin, ProfilingMixin, VerifyCostProxyMixin, DecodeGraphMixin, DraftGraphMixin, VerifyGraphMixin):
    MODEL_TYPE_DICT = {
        "deepseek_v2": DeepseekV2ForCausalLM,
        "qwen3": Qwen3ForCausalLM,
        "qwen3_moe": Qwen3MoeForCausalLM,
    }

    def __init__(self, config: Config, rank: int, event: Event | list[Event]):
        self.config = config
        hf_config = config.hf_config
        self.block_size = config.kvcache_block_size
        self.enforce_eager = config.enforce_eager
        self.world_size = config.tensor_parallel_size
        self.rank = rank
        self.event = event
        self.profile_enabled = bool(getattr(config, "engine_profile", False))
        self.profile_cuda_sync = bool(getattr(config, "engine_profile_cuda_sync", True))
        self._nvtx_ranges_enabled = bool(
            getattr(config, "profile_nvtx_ranges", False)
            or os.getenv("NANOVLLM_NVTX_RANGES", "0").strip().lower()
            in {"1", "true", "yes", "on"}
        )
        self._profile = defaultdict(float)
        self.layer_caches = {}
        self.cpu_expert_pool = {}
        self.gpu_fallback_runtime_reserve_bytes = 0
        self.gpu_fallback_staging_bytes = 0
        self.prefetch_runtime_reserve_bytes = 0
        self.cache_strategy = _create_cache_strategy_from_config(config)
        self.prefetch_strategy = create_prefetch_strategy(config.prefetch_strategy, config)
        self.runtime_meta_recorder: ModelRuntimeMetaRecorder | None = None
        self.prefetch_runtime: PrefetchRuntime | None = None
        self.prefetch_effective_enabled = False
        self._pending_prefetch_metadata: list[dict[str, object]] = []
        self._prefetch_step_id = 0
        self._skip_metadata_observe = os.getenv("NANOVLLM_PREFETCH_SKIP_OBSERVE", "0").strip().lower() in {
            "1", "true", "yes", "on"
        }
        self._prefetch_async_enabled = False
        self._prefetch_runtime_lock = threading.RLock()
        self._prefetch_profile_lock = threading.RLock()
        self._prefetch_worker_queue: Queue | None = None
        self._prefetch_worker_cv = threading.Condition()
        self._prefetch_worker_outstanding = 0
        self._prefetch_worker_key_counts: dict[tuple[str, int, int], int] = defaultdict(int)
        self._prefetch_device_handles: dict[tuple[str, int], list[object]] = defaultdict(list)
        self._prefetch_worker_error: BaseException | None = None
        self._prefetch_worker_thread: threading.Thread | None = None
        self._verify_boundary_worker_queue: Queue | None = None
        self._verify_boundary_worker_cv = threading.Condition()
        self._verify_boundary_worker_outstanding = 0
        self._verify_boundary_worker_error: BaseException | None = None
        self._verify_boundary_worker_thread: threading.Thread | None = None
        self._prefetch_trace_events: list[dict[str, object]] = []
        self._verify_prefetch_active = False
        self._current_verify_prefetch_step_id = -1
        self._verify_layer_compute_ms_ema: dict[int, float] = {}
        self._verify_layer_timing_events: list[tuple[int, torch.cuda.Event, torch.cuda.Event]] = []
        self._verify_layer_active_timing: dict[int, object] = {}
        self._verify_length_buckets: dict[int, defaultdict[str, float]] = defaultdict(
            lambda: defaultdict(float)
        )
        self._dual_queue_segment_timing_events: list[tuple[str, int, object, object]] = []
        self._verify_op_event_records: list[dict[str, object]] = []
        self._draft_op_event_records: list[dict[str, object]] = []
        self._verify_call_records: list[dict[str, object]] = []
        self._verify_metadata_records_by_step: dict[int, dict[str, object]] = {}
        self._verify_stream_timing_events: list[tuple[int, object, object]] = []
        self._verify_stream_ms_by_step: dict[int, float] = {}
        self._latency_cuda_timing_events: list[
            tuple[str, object, object]
        ] = []
        self._latency_verify_op_pending: list[
            tuple[int, tuple[int, ...], int, int]
        ] = []
        self._verify_cost_model = None
        self._verify_cost_proxy = None
        self._verify_cost_schema_version = 0
        self._verify_cost_round_active = False
        self._verify_cost_latest_prediction: dict[str, object] | None = None
        self._transfer_aware_profile_routes: list[object] = []
        self._active_draft_prefetch_step_id = -1
        self._draft_segment_metadata_enqueued_step_id = -1
        self._verify_segment_metadata_enqueued_step_id = -1
        self._draft_perfect_trace_enabled = os.getenv(
            "NANOVLLM_DRAFT_PERFECT_MATCH_TRACE", "0"
        ).strip().lower() in {"1", "true", "yes", "y", "on"}
        self._draft_perfect_refill_rejected = os.getenv(
            "NANOVLLM_DRAFT_PERFECT_MATCH_REFILL_REJECTED", "0"
        ).strip().lower() in {"1", "true", "yes", "y", "on"}
        self._draft_perfect_detail_limit = int(
            os.getenv("NANOVLLM_DRAFT_PERFECT_MATCH_DETAIL_LIMIT", "256") or "256"
        )
        self._draft_perfect_profile = defaultdict(float)
        self._draft_perfect_records: list[dict[str, object]] = []
        self._draft_perfect_last_verify_meta: dict[int, dict[str, torch.Tensor]] | None = None
        self._draft_perfect_pending: dict[str, object] | None = None
        self._draft_perfect_draft_meta_by_step: dict[int, dict[int, dict[str, torch.Tensor]]] = {}

        dist_url = f"tcp://localhost:{config.dist_port}"
        dist.init_process_group("nccl", dist_url, world_size=self.world_size, rank=rank)
        torch.cuda.set_device(rank)
        default_dtype = torch.get_default_dtype()
        torch.set_default_dtype(hf_config.torch_dtype)
        torch.set_default_device("cuda")
        setattr(hf_config, "enable_heterogeneous", config.enable_heterogeneous)
        self.model = self.MODEL_TYPE_DICT[hf_config.model_type](hf_config)
        if config.enable_heterogeneous and hasattr(self.model, "enable_heterogeneous_mode"):
            draft_reroute_profile = None
            draft_reroute_artifact_path = getattr(config, "draft_reroute_artifact", "")
            if draft_reroute_artifact_path:
                draft_reroute_profile = load_draft_reroute_profile(
                    draft_reroute_artifact_path,
                    num_experts=int(getattr(hf_config, "num_experts")),
                    expected_top_k=int(
                        getattr(
                            hf_config,
                            "num_experts_per_tok",
                            getattr(hf_config, "top_k", 0),
                        )
                    )
                    or None,
                    hf_config=hf_config,
                )
            if getattr(config, "draft_reroute_policy", "round_robin") == SIMILARITY_REPLACE:
                if (
                    draft_reroute_profile is None
                    or draft_reroute_profile.cond_sim is None
                    or draft_reroute_profile.skip_err is None
                ):
                    raise ValueError("similarity_replace requires cond_sim and skip_err calibration tensors")

            loader = HeterogeneousModelLoader(config, draft_reroute_profile=draft_reroute_profile)
            layer_caches, cpu_expert_pool = loader.load(self.model, config.model)
            self.layer_caches = layer_caches
            self.cpu_expert_pool = cpu_expert_pool
            if isinstance(self.cache_strategy, LFURankGuardStrategy):
                seed_lfu_rank_guard_from_profile(
                    self.cache_strategy,
                    draft_reroute_profile,
                    layer_indices=sorted(self.layer_caches),
                    top_k=int(getattr(hf_config, "num_experts_per_tok", getattr(hf_config, "top_k", 1))),
                )
            cpu_expert_execution_enabled = bool(
                getattr(config, "cpu_expert_execution_enabled", False)
            )
            # Without CPU execution, all misses may need grouped GPU slots.
            # With CPU execution, only unsupported large batches fall back, so
            # a reusable single-expert staging pair is sufficient.
            if not config.heterogeneous_gpu_cache_enabled:
                if not cpu_expert_execution_enabled:
                    raise ValueError("disabled GPU expert cache requires CPU expert execution")
                gpu_fallback_workspace = None
            elif not cpu_expert_execution_enabled:
                gpu_fallback_workspace = _create_gpu_fallback_workspace(
                    cpu_expert_pool, hf_config
                )
            else:
                gpu_fallback_workspace = _create_gpu_fallback_staging_workspace(
                    cpu_expert_pool, hf_config
                )
            self.gpu_fallback_runtime_reserve_bytes = (
                0 if not config.heterogeneous_gpu_cache_enabled else _gpu_fallback_runtime_reserve_bytes(
                    cpu_expert_pool,
                    cpu_expert_execution_enabled=cpu_expert_execution_enabled,
                    # The single-expert staging pair prevents dynamic weight
                    # allocation, while this whole-block reserve still covers
                    # post-sizing CUDA-graph/runtime allocations.
                    gpu_fallback_workspace=(
                        None
                        if isinstance(
                            gpu_fallback_workspace,
                            GpuFallbackStagingWorkspace,
                        )
                        else gpu_fallback_workspace
                    ),
                )
            )
            self.gpu_fallback_staging_bytes = (
                gpu_fallback_workspace.nbytes
                if isinstance(
                    gpu_fallback_workspace,
                    GpuFallbackStagingWorkspace,
                )
                else 0
            )
            self.prefetch_runtime_reserve_bytes = _prefetch_runtime_reserve_bytes(
                cpu_expert_pool,
                prefetch_enabled=bool(config.spec_enable_prefetch),
                staging_slots_per_layer=int(config.prefetch_staging_slots_per_layer),
                max_inflight=int(config.prefetch_max_inflight),
                segment_direct_active_mode=str(
                    config.predictive_segment_direct_active_mode
                ),
            )
            self.model.enable_heterogeneous_mode(
                layer_caches,
                cpu_expert_pool,
                cpu_expert_execution_enabled=getattr(config, "cpu_expert_execution_enabled", False),
                cpu_expert_parallel_mode=getattr(config, "cpu_expert_parallel_mode", "serial"),
                cpu_expert_num_threads=getattr(config, "cpu_expert_num_threads", 4),
                cpu_expert_backend=getattr(config, "cpu_expert_backend", "torch"),
                draft_cuda_graph_cpu_backend=getattr(config, "draft_cuda_graph_cpu_backend", "none"),
                cpu_expert_workspace_max_routes=getattr(config, "cpu_expert_workspace_max_routes", 8192),
                cpu_expert_packed_min_routes=getattr(config, "cpu_expert_packed_min_routes", 32),
                cpu_expert_strict_dtype=getattr(config, "cpu_expert_strict_dtype", True),
                cpu_gpu_parallel_execution_enabled=getattr(config, "cpu_gpu_parallel_execution_enabled", "auto"),
                cpu_gpu_parallel_min_cpu_route_ratio=getattr(config, "cpu_gpu_parallel_min_cpu_route_ratio", 0.0),
                spec_verify_miss_policy=getattr(config, "spec_verify_miss_policy", "cpu"),
                cache_strategy=getattr(config, "cache_strategy", "lru"),
                gpu_fallback_workspace=gpu_fallback_workspace,
                kt_weight_path=getattr(config, "model", ""),
                kt_method=getattr(config, "kt_method", "BF16"),
                kt_num_threads=getattr(config, "kt_num_threads", 0),
                kt_threadpool_count=getattr(config, "kt_threadpool_count", 1),
                kt_chunked_prefill_size=getattr(config, "kt_chunked_prefill_size", 4096),
                kt_direct_backend=getattr(config, "kt_direct_backend", "auto"),
                kt_graph_output_copy=getattr(config, "kt_graph_output_copy", "dma"),
                kt_llamafile_extension_path=getattr(
                    config, "kt_llamafile_extension_path", ""
                ),
                kt_single_weight=getattr(config, "kt_single_weight", True),
                kt_numa_nodes=getattr(config, "kt_numa_nodes", None) or None,
                kt_capture_bs=getattr(config, "kt_capture_bs", None),
                draft_reroute_policy=getattr(config, "draft_reroute_policy", "round_robin"),
                draft_reroute_gamma0=getattr(config, "draft_reroute_gamma0", 4.0),
                draft_reroute_miss_gate=getattr(
                    config,
                    "draft_reroute_miss_gate",
                    0.25,
                ),
                draft_reroute_protect_top1=getattr(
                    config,
                    "draft_reroute_protect_top1",
                    True,
                ),
                draft_reroute_profile=draft_reroute_profile,
                verify_compact_gpu_routes=getattr(
                    config,
                    "verify_compact_gpu_routes",
                    False,
                ),
                verify_all_cpu_experts=getattr(
                    config,
                    "verify_all_cpu_experts",
                    False,
                ),
            )
            exact_f16_q2_cpu_all_routes = (
                str(getattr(config, "inference_mode", "")) == "heter"
                and str(getattr(config, "kt_direct_backend", ""))
                == "llamafile_f16"
            )
            if hasattr(self.model, "set_graph_kt_cpu_all_routes_batch_sizes"):
                self.model.set_graph_kt_cpu_all_routes_batch_sizes(
                    {2} if exact_f16_q2_cpu_all_routes else set()
                )
            self.draft_scheduler = create_draft_scheduler(getattr(config, "draft_scheduler", "simple"))
            self.prefetch_effective_enabled = bool(config.spec_enable_prefetch) and config.inference_mode == "spec"

            if self.prefetch_effective_enabled:
                self.runtime_meta_recorder = ModelRuntimeMetaRecorder(config=config, hf_config=config.hf_config)
                runtime_kind = str(getattr(config, "prefetch_runtime_kind", "legacy"))
                prefetch_cls = {
                    "legacy": PrefetchRuntime,
                    "predictive": PredictivePrefetchRuntime,
                    "dual_queue": DualQueuePrefetchRuntime,
                }[runtime_kind]
                self.prefetch_runtime = prefetch_cls(
                    config=config,
                    layer_caches=self.layer_caches,
                    cpu_expert_pool=self.cpu_expert_pool,
                    cache_strategy=self.cache_strategy,
                    prefetch_strategy=self.prefetch_strategy,
                    runtime_meta_recorder=self.runtime_meta_recorder,
                )
                if hasattr(self.model, "set_runtime_meta_recorder"):
                    self.model.set_runtime_meta_recorder(self.runtime_meta_recorder)
                self._prefetch_async_enabled = bool(self.prefetch_effective_enabled)
                if self._prefetch_async_enabled:
                    self._prefetch_worker_queue = Queue()
                    self._prefetch_worker_thread = threading.Thread(
                        target=self._prefetch_worker_main,
                        name=f"prefetch-worker-rank{self.rank}",
                        daemon=True,
                    )
                    self._prefetch_worker_thread.start()
                    if self._verify_boundary_prefetch_async_enabled():
                        self._verify_boundary_worker_queue = Queue()
                        self._verify_boundary_worker_thread = threading.Thread(
                            target=self._verify_boundary_worker_main,
                            name=f"verify-boundary-prefetch-rank{self.rank}",
                            daemon=True,
                        )
                        self._verify_boundary_worker_thread.start()
        else:
            load_model(self.model, config.model)
            self.draft_scheduler = None

        # On-GPU acceptance predictor for the draft segment-graph path (rank 0 only;
        # sampling/acceptance happen on rank 0). Off unless explicitly enabled.
        self._acceptance_extractor = None
        self._pending_acceptance = False
        acceptance_is_online = bool(
            str(getattr(config, "acceptance_predictor_kind", "trained"))
            == "model_free"
            and str(
                getattr(config, "acceptance_model_free_source", "analytic")
            )
            == "online_history"
        )
        if (
            getattr(config, "acceptance_predictor_enabled", False)
            and self.rank == 0
            and not acceptance_is_online
        ):
            device = torch.device("cuda")
            expected_moe_layers = int(
                getattr(
                    hf_config,
                    "nanovllm_num_moe_layers",
                    hf_config.num_hidden_layers,
                )
            )
            pred_max_bs = min(config.max_num_seqs, getattr(config, "draft_cuda_graph_max_bs", 512))
            predictor_kind = str(
                getattr(config, "acceptance_predictor_kind", "trained")
            ).strip().lower()
            if predictor_kind == "model_free":
                from nanovllm.engine.speculative.model_free_acceptance import (
                    DraftModelFreeAcceptanceEstimator,
                )

                self._acceptance_extractor = DraftModelFreeAcceptanceEstimator(
                    num_layers=expected_moe_layers,
                    top_k=int(hf_config.num_experts_per_tok),
                    max_bs=pred_max_bs,
                    device=device,
                    entropy_gamma=float(
                        getattr(config, "acceptance_model_free_entropy_gamma", 0.2)
                    ),
                    svip_mode=str(
                        getattr(config, "acceptance_model_free_svip_mode", "entropy")
                    ),
                    route_kl_scale=float(
                        getattr(config, "acceptance_model_free_route_kl_scale", 2.0)
                    ),
                    # reroute_kl needs the draft original->effective route even
                    # when runtime-cache overlap remains the independent guard.
                    record_route=(
                        str(
                            getattr(
                                config,
                                "acceptance_model_free_svip_mode",
                                "entropy",
                            )
                        )
                        in {"reroute_kl", "reroute_entropy"}
                    ),
                    route_discount=bool(
                        getattr(config, "acceptance_model_free_route_discount", True)
                    )
                    and str(
                        getattr(
                            config,
                            "acceptance_model_free_route_source",
                            "overlap",
                        )
                    )
                    == "overlap",
                    route_floor=float(
                        getattr(config, "acceptance_model_free_route_floor", 0.5)
                    ),
                )
            else:
                from nanovllm.engine.speculative.acceptance_predictor import (
                    DraftAcceptanceFeatureExtractor,
                    load_acceptance_predictor,
                )

                predictor, pmeta = load_acceptance_predictor(
                    config.acceptance_predictor_path, device
                )
                if pmeta.num_layers != expected_moe_layers:
                    raise ValueError(
                        f"acceptance predictor num_layers={pmeta.num_layers} != model "
                        f"num_moe_layers={expected_moe_layers}"
                    )
                if pmeta.top_k != int(getattr(hf_config, "num_experts_per_tok", -1)):
                    raise ValueError(
                        f"acceptance predictor top_k={pmeta.top_k} != model "
                        f"num_experts_per_tok={getattr(hf_config, 'num_experts_per_tok', None)}"
                    )
                if pmeta.hidden_dim != int(hf_config.hidden_size):
                    raise ValueError(
                        f"acceptance predictor hidden_dim={pmeta.hidden_dim} != model "
                        f"hidden_size={hf_config.hidden_size}"
                    )
                self._acceptance_extractor = DraftAcceptanceFeatureExtractor(
                    predictor,
                    pmeta,
                    max_bs=pred_max_bs,
                    hidden_size=int(hf_config.hidden_size),
                    device=device,
                    step_horizon=int(
                        getattr(config, "acceptance_predictor_step_horizon", 32)
                    ),
                )
            self._acceptance_extractor.attach(self.model)

        self._configure_verify_cost_proxy()

        self._decode_graph_policy = "standard"
        self.sampler = Sampler()
        self.warmup_model()
        self.allocate_kv_cache()
        if not self.enforce_eager:
            # Spec mode decode uses draft-specific graph path; capturing standard decode graph
            # can hit non-capture-safe MoE planning ops and is unnecessary for spec execution.
            if self.config.inference_mode != "spec":
                self.capture_cudagraph()
            else:
                self.graph_bs = []
                self.graphs = {}
                self.graph_vars = {}
                self.graph_pool = None
            self.capture_draft_cudagraph()
            self.capture_verify_cudagraph()
        # Return to the implicit CPU default. Setting an explicit "cpu"
        # leaves DeviceContext installed and intercepts every torch API call,
        # including tensor methods on CUDA, throughout eager inference.
        torch.set_default_device(None)
        torch.set_default_dtype(default_dtype)

        if self.world_size > 1:
            if rank == 0:
                self.shm = SharedMemory(name="nanovllm", create=True, size=2**20)
                dist.barrier()
            else:
                dist.barrier()
                self.shm = SharedMemory(name="nanovllm")
                self.loop()

    def exit(self):
        self._flush_pending_prefetch_metadata(block=True)
        self._shutdown_prefetch_worker()
        if self.world_size > 1:
            self.shm.close()
            dist.barrier()
            if self.rank == 0:
                self.shm.unlink()
        if not self.enforce_eager:
            del self.graphs, self.graph_pool
            if hasattr(self, "draft_graphs"):
                del self.draft_graphs
            if hasattr(self, "draft_graph_pool"):
                del self.draft_graph_pool
        torch.cuda.synchronize()
        dist.destroy_process_group()

    def loop(self):
        while True:
            method_name, args = self.read_shm()
            self.call(method_name, *args)
            if method_name == "exit":
                break

    def read_shm(self):
        assert self.world_size > 1 and self.rank > 0
        self.event.wait()
        n = int.from_bytes(self.shm.buf[0:4], "little")
        method_name, *args = pickle.loads(self.shm.buf[4:n+4])
        self.event.clear()
        return method_name, args

    def write_shm(self, method_name, *args):
        assert self.world_size > 1 and self.rank == 0
        data = pickle.dumps([method_name, *args])
        n = len(data)
        self.shm.buf[0:4] = n.to_bytes(4, "little")
        self.shm.buf[4:n+4] = data
        for event in self.event:
            event.set()

    def call(self, method_name, *args):
        if self.world_size > 1 and self.rank == 0:
            self.write_shm(method_name, *args)
        method = getattr(self, method_name, None)
        return method(*args)

    def _record_profile(self, key: str, dt_sec: float) -> None:
        self._ensure_prefetch_internal_state()
        if self.profile_enabled and self.rank == 0:
            with self._prefetch_profile_lock:
                self._profile[key] += dt_sec * 1000.0

    def _run_model_eager(self, input_ids: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        logits = self.model.compute_logits(self.model(input_ids, positions))
        if hasattr(self.model, "get_and_reset_heterogeneous_profile") and self.rank == 0:
            prof = self.model.get_and_reset_heterogeneous_profile()
            for key, value in prof.items():
                self._profile[key] = float(self._profile.get(key, 0.0) + value)
        return logits

    def warmup_model(self):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        token_budget = int(getattr(self.config, "warmup_model_tokens", 0))
        if token_budget <= 0:
            token_budget = int(self.config.max_num_batched_tokens)
        seq_len = min(token_budget, int(self.config.max_model_len))
        num_seqs = max(
            1,
            min(token_budget // seq_len, int(self.config.max_num_seqs)),
        )
        seqs = [Sequence([0] * seq_len) for _ in range(num_seqs)]
        self.run(seqs, True)
        self._warmup_verify_layer_timings()
        if (
            getattr(self.config, "kt_graph_output_copy", "dma") == "mapped"
            and getattr(self.config, "verify_cuda_graph_kt_hybrid", False)
            and not self.enforce_eager
        ):
            from nanovllm.layers.fuse_moe.mapped_output import warmup_mapped_output_copies

            warmup_mapped_output_copies(
                self.config.verify_cuda_graph_bucket_steps,
                int(self.config.hf_config.hidden_size),
                self.model.lm_head.weight.dtype,
                self.model.lm_head.weight.device,
            )
        torch.cuda.empty_cache()

    @torch.inference_mode()
    def _warmup_verify_layer_timings(self) -> None:
        self._ensure_prefetch_internal_state()
        if not bool(getattr(self.config, "prefetch_verify_layer_enabled", True)):
            return
        if not getattr(self, "layer_caches", None):
            return
        if not hasattr(self.model, "set_verify_prefetch_controller"):
            return

        verify_tokens = max(1, int(getattr(self.config, "max_draft_tokens", 1)) + 1)
        verify_tokens = min(verify_tokens, int(self.config.max_model_len))
        num_seqs = max(1, min(self.config.max_num_seqs, self.config.max_num_batched_tokens // verify_tokens))
        seqs = [Sequence([0] * verify_tokens) for _ in range(num_seqs)]

        self._set_speculative_execution_mode("verify")
        self._verify_prefetch_active = True
        self._current_verify_prefetch_step_id = self._next_prefetch_step_id()
        self.model.set_verify_prefetch_controller(self)
        # Suppress prefetch during warmup: collect timing EMAs only, do not
        # modify GPU cache (publish/submit would permanently change active
        # slot contents and evict experts, breaking determinism between
        # prefetch-ON and prefetch-OFF runs).
        _saved_prefetch_runtime = getattr(self, "prefetch_runtime", None)
        if _saved_prefetch_runtime is not None:
            self.prefetch_runtime = None  # type: ignore[assignment]
        try:
            input_ids, positions = self.prepare_prefill(seqs)
            _ = self.model(input_ids, positions)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            self._poll_verify_layer_timing_events()
            if self.profile_enabled and self.rank == 0:
                with self._prefetch_profile_lock:
                    self._profile["verify_layer_timing_warmup_count"] += 1
        finally:
            if _saved_prefetch_runtime is not None:
                self.prefetch_runtime = _saved_prefetch_runtime  # type: ignore[assignment]
            self.model.set_verify_prefetch_controller(None)
            self._verify_prefetch_active = False
            self._current_verify_prefetch_step_id = -1
            self._set_speculative_execution_mode("normal")
            reset_context()

    def allocate_kv_cache(self):
        config = self.config
        hf_config = config.hf_config
        free, total = torch.cuda.mem_get_info()
        used = total - free
        peak = torch.cuda.memory_stats()["allocated_bytes.all.peak"]
        current = torch.cuda.memory_stats()["allocated_bytes.all.current"]
        num_kv_heads = hf_config.num_key_value_heads // self.world_size
        kv_head_dim = int(
            hf_config.nanovllm_kv_head_dim
            if hasattr(hf_config, "nanovllm_kv_head_dim")
            else hf_config.head_dim
        )
        block_bytes = 2 * hf_config.num_hidden_layers * self.block_size * num_kv_heads * kv_head_dim * hf_config.torch_dtype.itemsize
        available_bytes = int(
            total * config.gpu_memory_utilization - used - peak + current
        )
        (
            config.num_kvcache_blocks,
            raw_kvcache_blocks,
            runtime_reserve_blocks,
        ) = _kv_cache_block_budget(
            available_bytes,
            block_bytes,
            self.gpu_fallback_runtime_reserve_bytes
            + self.prefetch_runtime_reserve_bytes
            # CUDA graphs are captured after KV sizing. Keep one additional
            # whole KV block when zero-staging prefetch will allocate private
            # expert copies at runtime, so allocator/graph overhead cannot
            # consume the direct-active reserve.
            + (block_bytes if self.prefetch_runtime_reserve_bytes else 0),
            self.gpu_fallback_staging_bytes,
        )
        # Keep the sizing inputs on the rank-0 Config object.  Workload drivers
        # can then reject an impossible prompt/output pair before decode reaches
        # an opaque block-table failure.
        config.kvcache_block_bytes = int(block_bytes)
        config.gpu_total_memory_bytes = int(total)
        config.gpu_fallback_runtime_reserve_bytes = int(
            self.gpu_fallback_runtime_reserve_bytes
        )
        config.gpu_fallback_runtime_reserve_blocks = int(runtime_reserve_blocks)
        config.gpu_fallback_staging_bytes = int(self.gpu_fallback_staging_bytes)
        config.prefetch_runtime_reserve_bytes = int(
            self.prefetch_runtime_reserve_bytes
        )
        if config.num_kvcache_blocks <= 0:
            raise RuntimeError(
                "KV cache allocation has no usable blocks: "
                f"available_bytes={available_bytes}, block_bytes={block_bytes}, "
                f"raw_blocks={raw_kvcache_blocks}, "
                f"runtime_reserve_blocks={runtime_reserve_blocks}, "
                f"gpu_memory_utilization={config.gpu_memory_utilization}. "
                "Increase gpu_memory_utilization or reduce GPU expert/model memory."
            )
        if self.rank == 0:
            print(
                "[kv_cache] "
                f"blocks={config.num_kvcache_blocks} "
                f"block_size={self.block_size} "
                f"capacity_tokens={config.num_kvcache_blocks * self.block_size} "
                f"block_mib={block_bytes / (1024 ** 2):.2f} "
                f"raw_blocks={raw_kvcache_blocks} "
                f"fallback_reserve_mib={self.gpu_fallback_runtime_reserve_bytes / (1024 ** 2):.2f} "
                f"fallback_staging_mib={self.gpu_fallback_staging_bytes / (1024 ** 2):.2f} "
                f"prefetch_reserve_mib={self.prefetch_runtime_reserve_bytes / (1024 ** 2):.2f} "
                f"fallback_reserve_blocks={runtime_reserve_blocks} "
                f"gpu_memory_utilization={config.gpu_memory_utilization:.4f}",
                flush=True,
            )
        self.kv_cache = torch.empty(2, hf_config.num_hidden_layers, config.num_kvcache_blocks, self.block_size, num_kv_heads, kv_head_dim)
        layer_id = 0
        for module in self.model.modules():
            if hasattr(module, "k_cache") and hasattr(module, "v_cache"):
                module.k_cache = self.kv_cache[0, layer_id]
                module.v_cache = self.kv_cache[1, layer_id]
                layer_id += 1

    def prepare_block_tables(self, seqs: list[Sequence]):
        max_len = max(len(seq.block_table) for seq in seqs)
        block_tables = [seq.block_table + [-1] * (max_len - len(seq.block_table)) for seq in seqs]
        block_tables = torch.tensor(block_tables, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        return block_tables

    def prepare_prefill(self, seqs: list[Sequence]):
        input_ids = []
        positions = []
        cu_seqlens_q = [0]
        cu_seqlens_k = [0]
        max_seqlen_q = 0
        max_seqlen_k = 0
        slot_mapping = []
        block_tables = None
        for seq in seqs:
            seqlen = len(seq)
            input_ids.extend(seq[seq.num_cached_tokens:])
            positions.extend(list(range(seq.num_cached_tokens, seqlen)))
            seqlen_q = seqlen - seq.num_cached_tokens
            seqlen_k = seqlen
            cu_seqlens_q.append(cu_seqlens_q[-1] + seqlen_q)
            cu_seqlens_k.append(cu_seqlens_k[-1] + seqlen_k)
            max_seqlen_q = max(seqlen_q, max_seqlen_q)
            max_seqlen_k = max(seqlen_k, max_seqlen_k)
            if not seq.block_table:    # warmup
                continue

            # Build slot mapping token-by-token so non-block-aligned cached prefixes
            # (used by speculative verify) remain consistent with Q token count.
            for token_pos in range(seq.num_cached_tokens, seqlen):
                block_idx = token_pos // self.block_size
                offset_in_block = token_pos % self.block_size
                slot = seq.block_table[block_idx] * self.block_size + offset_in_block
                slot_mapping.append(slot)
        if cu_seqlens_k[-1] > cu_seqlens_q[-1]:    # prefix cache
            block_tables = self.prepare_block_tables(seqs)
        input_ids = torch.tensor(input_ids, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        positions = torch.tensor(positions, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        cu_seqlens_q = torch.tensor(cu_seqlens_q, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        cu_seqlens_k = torch.tensor(cu_seqlens_k, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        slot_mapping = torch.tensor(slot_mapping, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        set_context(True, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, slot_mapping, None, block_tables)
        return input_ids, positions

    def prepare_decode(self, seqs: list[Sequence]):
        input_ids = []
        positions = []
        slot_mapping = []
        context_lens = []
        for seq in seqs:
            input_ids.append(seq.last_token)
            positions.append(len(seq) - 1)
            context_lens.append(len(seq))
            slot_mapping.append(seq.block_table[-1] * self.block_size + seq.last_block_num_tokens  - 1)
        input_ids = torch.tensor(input_ids, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        positions = torch.tensor(positions, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        slot_mapping = torch.tensor(slot_mapping, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        context_lens = torch.tensor(context_lens, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        block_tables = self.prepare_block_tables(seqs)
        set_context(False, slot_mapping=slot_mapping, context_lens=context_lens, block_tables=block_tables)
        return input_ids, positions

    def prepare_sample(self, seqs: list[Sequence]):
        temperatures = []
        top_ks = []
        top_ps = []
        for seq in seqs:
            temperatures.append(seq.temperature)
            top_ks.append(seq.top_k)
            top_ps.append(seq.top_p)
        temperatures = torch.tensor(temperatures, dtype=torch.float32, pin_memory=True).cuda(non_blocking=True)
        return temperatures, top_ks, top_ps

    @torch.inference_mode()
    def run_model(self, input_ids: torch.Tensor, positions: torch.Tensor, is_prefill: bool):
        if is_prefill or self.enforce_eager or input_ids.size(0) > 512:
            return self._run_model_eager(input_ids, positions)

        if self._decode_graph_policy == "draft":
            if self._can_use_draft_cudagraph(input_ids.size(0)):
                return self._replay_draft_graph(input_ids, positions)
            # Correctness-first: draft mode must not replay standard decode graph.
            return self._run_model_eager(input_ids, positions)

        if self._can_use_standard_cudagraph(input_ids.size(0)):
            return self._replay_standard_graph(input_ids, positions)
        return self._run_model_eager(input_ids, positions)


    def run(self, seqs: list[Sequence], is_prefill: bool, return_logits: bool = False):
        phase = "prefill" if is_prefill else "decode"
        t0 = perf_counter()
        input_ids, positions = self.prepare_prefill(seqs) if is_prefill else self.prepare_decode(seqs)
        self._record_profile("prepare_prefill_ms" if is_prefill else "prepare_decode_ms", perf_counter() - t0)
        prefetch_runtime = getattr(self, "prefetch_runtime", None)
        runtime_meta_recorder = getattr(self, "runtime_meta_recorder", None)
        prefill_step_id = None
        if prefetch_runtime is not None and runtime_meta_recorder is not None:
            self._flush_pending_prefetch_metadata(block=False)
        if is_prefill and prefetch_runtime is not None and runtime_meta_recorder is not None:
            prefill_step_id = self._next_prefetch_step_id()
            token_count = int(input_ids.numel())
            self._wait_for_prefetch_device_reuse(mode="prefill", token_capacity=token_count)
            runtime_meta_recorder.arm(
                mode="prefill",
                step_id=prefill_step_id,
                token_capacity=token_count,
                logical_token_count=token_count,
            )
        if self.profile_enabled and self.rank == 0:
            self._profile["prepare_count"] += 1
            self._profile["prefill_count"] += int(is_prefill)
            self._profile["decode_count"] += int(not is_prefill)

        t0 = perf_counter()
        sample_params = self.prepare_sample(seqs) if self.rank == 0 else None
        dt = perf_counter() - t0
        self._record_profile("prepare_sample_ms", dt)
        self._record_profile(f"prepare_sample_{phase}_ms", dt)

        t0 = perf_counter()
        logits = self.run_model(input_ids, positions, is_prefill)
        if self.profile_enabled and self.profile_cuda_sync:
            torch.cuda.synchronize()
        dt = perf_counter() - t0
        self._record_profile("run_model_ms", dt)
        self._record_profile(f"run_model_{phase}_ms", dt)

        t0 = perf_counter()
        sample_timing = (
            self._start_latency_cuda_timing()
            if (
                self.rank == 0
                and str(getattr(self, "_decode_graph_policy", "standard"))
                == "draft"
            )
            else None
        )
        acceptance_extractor = getattr(self, "_acceptance_extractor", None)
        reuse_sampler_entropy = bool(
            self.rank == 0
            and not is_prefill
            and str(getattr(self, "_decode_graph_policy", "standard")) == "draft"
            and bool(
                getattr(
                    acceptance_extractor,
                    "consume_sampler_entropy",
                    False,
                )
            )
            and bool(
                getattr(self, "_draft_acceptance_for_call", True)
            )
            and self._can_use_draft_segment_graph(len(seqs))
        )
        sample_result = (
            self.sampler(
                logits,
                *sample_params,
                return_entropy=reuse_sampler_entropy,
            )
            if self.rank == 0
            else None
        )
        if reuse_sampler_entropy:
            sampled, sampler_entropy = sample_result
            self._complete_deferred_draft_acceptance(
                len(seqs), sampler_entropy
            )
        else:
            sampled = sample_result
        self._finish_latency_cuda_timing("draft_sample", sample_timing)
        token_ids = (
            readback_list(
                sampled,
                pinned=getattr(self.config, "cuda_readback_mode", "pageable") == "pinned",
            )
            if sampled is not None else None
        )
        self._poll_latency_cuda_timings(block=False)
        if self.profile_enabled and self.profile_cuda_sync:
            torch.cuda.synchronize()
        dt = perf_counter() - t0
        self._record_profile("sample_ms", dt)
        self._record_profile(f"sample_{phase}_ms", dt)

        if self.profile_enabled and self.rank == 0:
            self._profile["tokens_in_total"] += int(input_ids.numel())
            self._profile["run_count"] += 1

        if is_prefill and prefetch_runtime is not None and runtime_meta_recorder is not None and prefill_step_id is not None:
            host_buffer_slot, _ = self._acquire_prefetch_host_buffer_slot(
                mode="prefill",
                token_capacity=int(input_ids.numel()),
            )
            if host_buffer_slot is not None:
                enqueue_t0 = perf_counter()
                handle = runtime_meta_recorder.offload_async(
                    prefetch_runtime.metadata_stream,
                    host_buffer_slot=host_buffer_slot,
                )
                enqueue_ms = (perf_counter() - enqueue_t0) * 1000.0
                self._enqueue_prefetch_metadata(
                    mode="prefill",
                    step_id=prefill_step_id,
                    handle=handle,
                    enqueue_ms=enqueue_ms,
                    host_buffer_slot=host_buffer_slot,
                )
            runtime_meta_recorder.reset()
            self._flush_pending_prefetch_metadata(block=False)

        reset_context()
        if return_logits and self.rank == 0:
            return token_ids, logits
        return token_ids

    def forget_acceptance_state(self, seq_ids) -> None:
        """Drop per-sequence acceptance-predictor history for finished sequences."""
        extractor = getattr(self, "_acceptance_extractor", None)
        if extractor is not None and seq_ids:
            extractor.forget(seq_ids)

    def _set_speculative_execution_mode(self, mode: str):
        if hasattr(self.model, "set_speculative_execution_mode"):
            draft_top_c = getattr(self.config, "draft_top_c", 0)
            self.model.set_speculative_execution_mode(mode, self.draft_scheduler, draft_top_c)

    @torch.inference_mode()
    @nvtx_range("nano:run_draft_total")
    def run_draft(
        self,
        seqs: list[Sequence],
        return_logits: bool = False,
        observe_verify_cost: bool = True,
        predict_verify_cost: bool = True,
        verify_cost_lookahead_tokens: int | None = None,
        verify_cost_next_draft_ms: float | None = None,
        collect_acceptance: bool = True,
    ) -> tuple:
        """Draft decode path with explicit draft plan execution inside MoE blocks."""
        self._ensure_prefetch_internal_state()
        t0 = perf_counter()
        step_id = self._next_prefetch_step_id()
        prefetch_runtime = getattr(self, "prefetch_runtime", None)
        runtime_meta_recorder = getattr(self, "runtime_meta_recorder", None)
        if prefetch_runtime is not None and runtime_meta_recorder is not None:
            self._flush_pending_prefetch_metadata(block=False)

        mode_set_t0 = perf_counter()
        draft_graph_replay_mode = self._can_use_draft_cudagraph(len(seqs))
        draft_cpu_graph_mode = False
        if not draft_graph_replay_mode:
            self._set_speculative_execution_mode("draft")
            draft_cpu_graph_mode = self._can_use_draft_cpu_cudagraph()
            if draft_cpu_graph_mode and hasattr(self.model, "set_draft_cpu_graph_mode"):
                self.model.set_draft_cpu_graph_mode(True)
        elif self.profile_enabled and self.rank == 0:
            self._profile["run_draft_graph_mode_set_skipped_count"] += 1
        self._decode_graph_policy = "draft"
        self._active_draft_prefetch_step_id = int(step_id)
        self._draft_segment_metadata_enqueued_step_id = -1
        if prefetch_runtime is not None and self._prefetch_runtime_mode() == "draft_segment_indexed":
            with self._prefetch_runtime_lock:
                prefetch_runtime.begin_draft_iteration(step_id=step_id)
        mode_set_ms = (perf_counter() - mode_set_t0) * 1000.0
        if self.profile_enabled and self.rank == 0:
            self._profile["run_draft_mode_set_ms"] += mode_set_ms

        try:
            prefetch_before_ms = 0.0
            draft_capacity = len(seqs)
            if prefetch_runtime is not None and runtime_meta_recorder is not None:
                before_t0 = perf_counter()
                if self._can_use_draft_cudagraph(len(seqs)):
                    draft_capacity = next(x for x in self.draft_graph_bs if x >= len(seqs))

                with self._prefetch_runtime_lock:
                    if getattr(self.config, "predictive_draft_drain", True):
                        prefetch_runtime.drain_direct_active_ready(step_id=step_id)
                    else:
                        # Cyclic updates own independent staging. An unfinished
                        # transfer can cross token boundaries without changing
                        # the old active weights read by the next graph.
                        prefetch_runtime.publish_direct_active_ready(step_id=step_id)
                # Predictive prefetcher: submit phase-1 cold-start here, AFTER the
                # drain (so it is not synchronized by it) and BEFORE self.run, so
                # its async H2D overlaps with segment-0 compute (guarded; legacy
                # runtime has no such method -> no-op).
                maybe_submit_phase1 = getattr(prefetch_runtime, "maybe_submit_phase1", None)
                if maybe_submit_phase1 is not None:
                    with self._prefetch_runtime_lock:
                        maybe_submit_phase1(step_id)
                self._wait_for_prefetch_device_reuse(mode="draft", token_capacity=draft_capacity)
                runtime_meta_recorder.arm(
                    mode="draft",
                    step_id=step_id,
                    token_capacity=draft_capacity,
                    logical_token_count=len(seqs),
                )
                prefetch_before_ms = (perf_counter() - before_t0) * 1000.0
                if self.profile_enabled and self.rank == 0:
                    with self._prefetch_profile_lock:
                        self._profile["run_draft_prefetch_before_ms"] += prefetch_before_ms
                    self._trace_prefetch_interval(
                        name="run_draft_prefetch_before",
                        start_ms=before_t0 * 1000.0,
                        duration_ms=prefetch_before_ms,
                        step_id=step_id,
                        mode="draft",
                        tid="main",
                    )

            self._draft_acceptance_for_call = bool(collect_acceptance)
            acceptance_extractor = (
                getattr(self, "_acceptance_extractor", None)
                if collect_acceptance
                else None
            )
            if (
                not collect_acceptance
                and getattr(self, "_acceptance_extractor", None) is not None
                and self.profile_enabled
                and self.rank == 0
            ):
                self._profile[
                    "draft_model_free_acceptance_skipped_count"
                ] += 1.0
            if acceptance_extractor is not None:
                # Stage per-sequence history state into the static input buffer
                # before the draft forward; the tail graph consumes it on-GPU.
                self._pending_acceptance = False
                acceptance_extractor.write_state_in(seqs)

            core_run_t0 = perf_counter()
            profile_dir = str(
                getattr(self.config, "draft_torch_profile_dir", "")
                or os.getenv("NANOVLLM_DRAFT_TORCH_PROFILE_DIR", "")
            ).strip()
            capture_draft_profile = (
                bool(profile_dir)
                and self.rank == 0
                and not bool(getattr(self, "_draft_torch_profile_done", False))
            )
            if capture_draft_profile:
                os.makedirs(profile_dir, exist_ok=True)
                from torch.profiler import ProfilerActivity, profile, record_function

                with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=False) as prof:
                    with record_function("nanovllm::draft.core_run_actual"):
                        run_result = self.run(seqs, False, return_logits=return_logits)
                torch.cuda.synchronize()
                _export_torch_profile_summary(
                    prof,
                    profile_dir,
                    "draft_forward",
                    self.rank,
                    {
                        "draft_tokens": int(len(seqs)),
                        "draft_capacity": int(draft_capacity),
                        "used_draft_segment_graph": bool(self._can_use_draft_segment_graph(len(seqs))),
                        "used_draft_cuda_graph": bool(self._can_use_draft_cudagraph(len(seqs))),
                    },
                )
                self._draft_torch_profile_done = True
            else:
                run_result = self.run(seqs, False, return_logits=return_logits)
            if return_logits and self.rank == 0:
                token_ids, draft_logits = run_result
            else:
                token_ids = run_result
                draft_logits = None

            acceptance_alpha = None
            acceptance_diagnostics = None
            verify_cost_prediction = None
            if acceptance_extractor is not None and getattr(self, "_pending_acceptance", False):
                # Reads alpha + updated history state (one D2H, after the sampler
                # sync already forced by self.run) and advances host history state.
                include_routes = (
                    (
                        getattr(self, "_verify_cost_proxy", None) is not None
                        or bool(
                            getattr(
                                self.config,
                                "transfer_aware_profile",
                                False,
                            )
                        )
                    )
                    and bool(observe_verify_cost)
                )
                readback_t0 = (
                    perf_counter()
                    if self.profile_enabled and self.rank == 0
                    else 0.0
                )
                acceptance_outputs = acceptance_extractor.read_outputs(
                    seqs,
                    include_original_routes=include_routes,
                )
                if self.profile_enabled and self.rank == 0:
                    readback_ms = (perf_counter() - readback_t0) * 1000.0
                    with self._prefetch_profile_lock:
                        self._profile["acceptance_readback_ms"] += readback_ms
                        self._profile["acceptance_readback_count"] += 1.0
                if include_routes:
                    acceptance_alpha, original_routes = acceptance_outputs
                    if (
                        getattr(self, "_verify_cost_model", None) is None
                        and bool(
                            getattr(
                                self.config,
                                "transfer_aware_profile",
                                False,
                            )
                        )
                    ):
                        self._transfer_aware_profile_routes.append(
                            original_routes.astype(
                                "int16", copy=True
                            ).tolist()
                        )
                    verify_cost_prediction = self._predict_verify_cost_from_draft_routes(
                        seq_count=len(seqs),
                        original_routes=original_routes,
                        predict=bool(predict_verify_cost),
                        lookahead_logical_tokens=verify_cost_lookahead_tokens,
                        next_draft_ms=verify_cost_next_draft_ms,
                    )
                    if (
                        verify_cost_prediction is not None
                        and self.profile_enabled
                        and self.rank == 0
                    ):
                        verify_cost_prediction["verify_cost_runtime_readback_ms"] = (
                            readback_ms
                        )
                        verify_cost_prediction["verify_cost_runtime_hotpath_ms"] = (
                            readback_ms
                            + float(
                                verify_cost_prediction.get(
                                    "verify_cost_runtime_total_ms", 0.0
                                )
                            )
                        )
                else:
                    acceptance_alpha = acceptance_outputs
                get_diagnostics = getattr(
                    acceptance_extractor, "get_last_diagnostics", None
                )
                if get_diagnostics is not None:
                    acceptance_diagnostics = get_diagnostics()
                if (
                    str(
                        getattr(
                            self.config,
                            "acceptance_model_free_route_source",
                            "overlap",
                        )
                    )
                    == "runtime_cache"
                    and bool(
                        getattr(
                            self.config,
                            "acceptance_model_free_route_discount",
                            True,
                        )
                    )
                ):
                    overlap, route_factor, route_step = (
                        self._get_model_free_runtime_route_signal()
                    )
                    acceptance_diagnostics = dict(
                        acceptance_diagnostics or {}
                    )
                    # Keep the estimator's original-vs-effective-reroute
                    # overlap intact.  Runtime-cache overlap is a different
                    # signal (target route vs current GPU residency); folding
                    # the two into the same key previously discarded reroute
                    # information before the controller could consume it.
                    acceptance_diagnostics[
                        "acceptance_model_free_runtime_cache_overlap"
                    ] = [overlap for _ in seqs]
                    acceptance_diagnostics[
                        "acceptance_model_free_runtime_cache_factor"
                    ] = [route_factor for _ in seqs]
                    acceptance_diagnostics[
                        "acceptance_model_free_runtime_cache_signal_step"
                    ] = int(route_step)
                self._pending_acceptance = False
            core_run_ms = (perf_counter() - core_run_t0) * 1000.0
            if self.profile_enabled and self.rank == 0:
                with self._prefetch_profile_lock:
                    self._profile["run_draft_core_run_ms"] += core_run_ms
                self._trace_prefetch_interval(
                    name="run_draft_core_run",
                    start_ms=core_run_t0 * 1000.0,
                    duration_ms=core_run_ms,
                    step_id=step_id,
                    mode="draft",
                    tid="main",
                )

            if prefetch_runtime is not None and runtime_meta_recorder is not None:
                segment_metadata_enqueued = (
                    int(getattr(self, "_draft_segment_metadata_enqueued_step_id", -1)) == int(step_id)
                )
                if not segment_metadata_enqueued:
                    host_buffer_slot, _ = self._acquire_prefetch_host_buffer_slot(
                        mode="draft",
                        token_capacity=draft_capacity,
                    )
                    if host_buffer_slot is not None:
                        enqueue_t0 = perf_counter()
                        handle = runtime_meta_recorder.offload_async(
                            prefetch_runtime.metadata_stream,
                            host_buffer_slot=host_buffer_slot,
                        )
                        enqueue_ms = (perf_counter() - enqueue_t0) * 1000.0
                        self._enqueue_prefetch_metadata(
                            mode="draft",
                            step_id=step_id,
                            handle=handle,
                            enqueue_ms=enqueue_ms,
                            host_buffer_slot=host_buffer_slot,
                            submit_after_phase=None if self._dual_queue_prefetch_enabled() else "after_draft",
                            record_model_free_route=bool(
                                collect_acceptance
                                and getattr(
                                    self.config,
                                    "acceptance_model_free_route_discount",
                                    True,
                                )
                                and str(
                                    getattr(
                                        self.config,
                                        "acceptance_model_free_route_source",
                                        "overlap",
                                    )
                                )
                                == "runtime_cache"
                            ),
                        )
                runtime_meta_recorder.reset()
                self._flush_pending_prefetch_metadata(block=False)
            prefetch_state = {"prefetch_step_id": step_id}
            if (
                str(
                    getattr(
                        self.config,
                        "acceptance_predictor_kind",
                        "trained",
                    )
                )
                == "model_free"
                and str(
                    getattr(
                        self.config,
                        "acceptance_model_free_route_source",
                        "overlap",
                    )
                )
                == "runtime_cache"
            ):
                prefetch_state.update(
                    self._get_model_free_runtime_route_features()
                )
            if acceptance_alpha is not None:
                prefetch_state["acceptance_alpha"] = acceptance_alpha
            if acceptance_diagnostics:
                prefetch_state.update(acceptance_diagnostics)
            if verify_cost_prediction is not None:
                prefetch_state.update(verify_cost_prediction)
            if return_logits and self.rank == 0:
                return token_ids, prefetch_state, draft_logits
            return token_ids, prefetch_state
        finally:
            self._draft_acceptance_for_call = True
            self._decode_graph_policy = "standard"
            self._active_draft_prefetch_step_id = -1
            self._draft_segment_metadata_enqueued_step_id = -1
            if draft_cpu_graph_mode and hasattr(self.model, "set_draft_cpu_graph_mode"):
                self.model.set_draft_cpu_graph_mode(False)
            if not draft_graph_replay_mode:
                self._set_speculative_execution_mode("normal")
            if self.profile_enabled:
                if self.profile_cuda_sync:
                    torch.cuda.synchronize()
                self._record_profile("run_draft_total_ms", perf_counter() - t0)
                if self.rank == 0:
                    self._profile["run_draft_count"] += 1

    def wait_prefetch_for_verify(self, step_id: int) -> dict[str, float]:
        self._ensure_prefetch_internal_state()
        prefetch_runtime = getattr(self, "prefetch_runtime", None)
        if prefetch_runtime is None:
            return {}
        # Keep prefetch fully opportunistic: verify should consume only transfers
        # that are already complete instead of draining metadata work on the main path.
        metadata_drain_ms = 0.0
        self._flush_pending_prefetch_metadata(block=False)
        t0 = perf_counter()
        with self._prefetch_runtime_lock:
            prefetch_runtime.wait_for_verify(
                step_id=step_id,
                timeout_ms=float(self.config.prefetch_verify_wait_ms),
            )
            if self._prefetch_runtime_mode() == "draft_segment_indexed":
                prefetch_runtime.end_draft_iteration()
        verify_wait_ms = (perf_counter() - t0) * 1000.0
        self._trace_prefetch_interval(
            name="verify_prefetch_wait",
            start_ms=t0 * 1000.0,
            duration_ms=verify_wait_ms,
            step_id=step_id,
            mode="verify",
            tid="main",
        )
        return {
            "verify_prefetch_metadata_drain_ms": metadata_drain_ms,
            "verify_prefetch_wait_ms": verify_wait_ms,
        }

    @torch.inference_mode()
    @nvtx_range("nano:run_verify_total")
    def run_verify(
        self,
        seqs: list[Sequence],
        verify_lengths: list[int],
        return_logits: bool = False,
    ):
        """Run one-shot verify in prefill-like mode and return traces or logits."""
        self._ensure_prefetch_internal_state()
        had_verify_cost_round = bool(getattr(self, "_verify_cost_round_active", False))
        self._verify_cost_round_active = False
        if not had_verify_cost_round:
            self._verify_cost_latest_prediction = None
        self._poll_verify_stream_timings(block=False)
        self._poll_latency_cuda_timings(block=False)
        self._collect_latency_verify_op_timings(block=False)
        total_t0 = perf_counter()
        step_id = self._next_prefetch_step_id()
        prefetch_runtime = getattr(self, "prefetch_runtime", None)
        runtime_meta_recorder = getattr(self, "runtime_meta_recorder", None)
        if prefetch_runtime is not None and runtime_meta_recorder is not None:
            self._flush_pending_prefetch_metadata(block=False)
        note_verify_step = getattr(prefetch_runtime, "note_verify_step", None)
        if note_verify_step is not None:
            note_verify_step(step_id)
        verify_delta_keys = (
            "verify_cpu_routes_sum",
            "verify_realized_cpu_expert_count_sum",
            "verify_pre_transfer_cache_miss_sum",
            "verify_pre_transfer_active_count_sum",
            "verify_activated_expert_set_size_sum",
            "verify_moe_profile_count",
            "verify_kt_hybrid_segment_graph_replay_count",
            "verify_kt_hybrid_graph_replay_count",
            "verify_segment_graph_replay_enqueue_count",
            "verify_segment_graph_replay_enqueue_ms",
            "verify_segment_metadata_enqueue_count",
            "verify_segment_metadata_enqueue_ms",
            "verify_deferred_segment_metadata_enqueue_total_ms",
            "run_verify_kt_hybrid_metadata_wait_ms",
            "run_verify_kt_hybrid_metadata_collect_ms",
            "run_verify_kt_hybrid_metadata_observe_ms",
            "run_verify_kt_hybrid_metadata_enqueue_ms",
            "run_verify_kt_hybrid_metadata_record_consumed_ms",
            "run_verify_kt_hybrid_metadata_mark_access_ms",
            "verify_tpot_dynamic_budget_applied_count",
            "verify_tpot_dynamic_budget_token_sum",
            "verify_tpot_dynamic_budget_value_sum",
        )
        if self.profile_enabled and self.rank == 0:
            with self._prefetch_profile_lock:
                _verify_profile_start = {
                    key: float(self._profile.get(key, 0.0))
                    for key in verify_delta_keys
                }
        else:
            _verify_profile_start = {}
        self._set_speculative_execution_mode("verify")
        t0 = perf_counter()
        input_ids, positions = self.prepare_prefill(seqs)
        self._record_profile("verify_prepare_prefill_ms", perf_counter() - t0)
        token_count = int(input_ids.numel())
        verify_bucket = (
            int(self._select_verify_bucket(token_count))
            if bool(getattr(self.config, "verify_cuda_graph", False))
            and getattr(self, "verify_graph_bs", None)
            else int(token_count)
        )
        transfer_profile_snapshot = None
        if (
            bool(getattr(self.config, "transfer_aware_profile", False))
            and self.rank == 0
        ):
            snapshot_now_ms = perf_counter() * 1000.0
            with self._prefetch_runtime_lock:
                cache_rows = {}
                for layer_idx, cache in self._logical_moe_layer_caches().items():
                    cache_rows[str(int(layer_idx))] = {
                        "resident_experts": [
                            int(expert_idx)
                            for expert_idx, cached in enumerate(
                                getattr(cache, "cached_expert_mask_host", ())
                            )
                            if bool(cached)
                        ],
                        "slots": [
                            int(value)
                            for value in getattr(cache, "slot_to_expert", ())
                        ],
                        "pending": [
                            int(value)
                            for value in getattr(
                                cache, "active_slot_pending_expert", ()
                            )
                        ],
                        "last_access_step": [
                            int(value)
                            for value in getattr(cache, "last_access_step", ())
                        ],
                        "access_count": [
                            int(value)
                            for value in getattr(cache, "access_count", ())
                        ],
                    }
                inflight_rows = []
                for ticket in getattr(prefetch_runtime, "inflight", {}).values():
                    ready = bool(getattr(ticket, "ready", False))
                    ready_event = getattr(ticket, "ready_event", None)
                    if not ready and ready_event is not None:
                        ready = bool(ready_event.query())
                    inflight_rows.append(
                        {
                            "step_id": int(ticket.step_id),
                            "layer_idx": int(ticket.layer_idx),
                            "expert_idx": int(ticket.expert_idx),
                            "source": str(ticket.source),
                            "ready": bool(ready),
                            "direct_active": bool(ticket.direct_active),
                            "active_slot_idx": int(ticket.active_slot_idx),
                            "active_slot_prev_expert": int(
                                ticket.active_slot_prev_expert
                            ),
                            "segment_id": int(ticket.segment_id),
                            "submit_ts_ms": float(ticket.submit_ts_ms),
                            "age_ms": max(
                                0.0,
                                snapshot_now_ms - float(ticket.submit_ts_ms),
                            ),
                            "num_bytes": int(ticket.num_bytes),
                            "transfer_stream_idx": int(
                                ticket.transfer_stream_idx
                            ),
                        }
                    )
                transfer_profile_snapshot = {
                    "cache_layers": cache_rows,
                    "inflight": inflight_rows,
                    "round_loaded": {
                        str(int(layer_idx)): sorted(
                            int(value) for value in experts
                        )
                        for layer_idx, experts in getattr(
                            prefetch_runtime, "_round_loaded", {}
                        ).items()
                    },
                }
        verify_forward_ms = 0.0
        _original_verify_prefetch_max = None
        _dynamic_verify_prefetch_budget_applied = False
        _dynamic_verify_prefetch_budget_value = int(getattr(self.config, "verify_prefetch_max_per_boundary", 0))
        if (
            bool(getattr(self.config, "verify_prefetch_tpot_dynamic_budget_enabled", False))
            and str(getattr(self.config, "draft_stop_policy", "")).strip().lower() == "tpot"
            and token_count <= int(getattr(
                self.config,
                "verify_prefetch_tpot_dynamic_budget_token_threshold",
                10,
            ))
        ):
            _original_verify_prefetch_max = int(getattr(self.config, "verify_prefetch_max_per_boundary", 0))
            small_budget = max(0, int(getattr(
                self.config,
                "verify_prefetch_tpot_dynamic_budget_small",
                _original_verify_prefetch_max,
            )))
            self.config.verify_prefetch_max_per_boundary = min(_original_verify_prefetch_max, small_budget)
            _dynamic_verify_prefetch_budget_applied = True
            _dynamic_verify_prefetch_budget_value = int(self.config.verify_prefetch_max_per_boundary)
            if self.profile_enabled and self.rank == 0:
                with self._prefetch_profile_lock:
                    self._profile["verify_tpot_dynamic_budget_applied_count"] += 1.0
                    self._profile["verify_tpot_dynamic_budget_token_sum"] += float(token_count)
                    self._profile["verify_tpot_dynamic_budget_value_sum"] += float(
                        self.config.verify_prefetch_max_per_boundary
                    )

        _use_kt_hybrid = bool(getattr(self.config, "verify_cuda_graph_kt_hybrid", False))
        _verify_meta_mode = "verify_kt_hybrid" if _use_kt_hybrid else "verify"
        skip_verify_metadata = self._skip_verify_metadata_offload()
        if prefetch_runtime is not None and runtime_meta_recorder is not None and not skip_verify_metadata:
            _meta_capacity = max(self.verify_graph_bs) if (_use_kt_hybrid and self.verify_graph_bs) else token_count
            self._wait_for_prefetch_device_reuse(mode=_verify_meta_mode, token_capacity=_meta_capacity)
            if not _use_kt_hybrid:
                runtime_meta_recorder.arm(
                    mode=_verify_meta_mode,
                    step_id=step_id,
                    token_capacity=_meta_capacity,
                    logical_token_count=token_count,
                )

        verify_layer_prefetch_enabled = (
            prefetch_runtime is not None
            and runtime_meta_recorder is not None
            and bool(getattr(self.config, "prefetch_verify_layer_enabled", True))
            and hasattr(self.model, "set_verify_prefetch_controller")
        )
        if verify_layer_prefetch_enabled:
            self._verify_prefetch_active = True
            self._current_verify_prefetch_step_id = int(step_id)
            self.model.set_verify_prefetch_controller(self)

        used_verify_graph = False
        used_verify_segment_graph = False
        # compute_logits() slices prefill outputs to last token per sequence.
        # Verify needs logits for every queried token position.
        try:
            t0 = perf_counter()
            verify_stream_timing = self._start_verify_stream_timing()

            def _execute_verify_forward():
                nonlocal used_verify_graph, used_verify_segment_graph
                breakdown_sync = bool(os.getenv("NANOVLLM_VERIFY_BREAKDOWN_SYNC", "").strip())
                used_verify_graph = self._can_use_verify_cudagraph(
                    int(input_ids.numel())
                )
                if used_verify_graph:
                    if getattr(self.config, "verify_cuda_graph_kt_hybrid", False):
                        if self._verify_segment_graph_enabled():
                            used_verify_segment_graph = True
                            self._nvtx_push("nano:verify_segment_graph_dispatch")
                            try:
                                hidden = self._run_verify_with_kt_hybrid_segment_graph(
                                    input_ids,
                                    positions,
                                    step_id=step_id,
                                )
                            finally:
                                self._nvtx_pop()
                        else:
                            self._nvtx_push("nano:verify_kt_hybrid_graph_total")
                            try:
                                hidden = self._run_verify_with_kt_hybrid_graph(
                                    input_ids,
                                    positions,
                                    step_id=step_id,
                                )
                            finally:
                                self._nvtx_pop()
                    else:
                        self._nvtx_push("nano:verify_prefix_graph_total")
                        try:
                            hidden = self._run_verify_with_prefix_graph(input_ids, positions)
                        finally:
                            self._nvtx_pop()
                    lm_head_t0 = perf_counter()
                    lm_head_timing = self._start_latency_cuda_timing()
                    self._nvtx_push("nano:verify_lm_head")
                    try:
                        logits_out = F.linear(hidden, self.model.lm_head.weight)
                    finally:
                        self._nvtx_pop()
                    self._finish_latency_cuda_timing(
                        "verify_lm_head", lm_head_timing
                    )
                    self._record_profile("verify_lm_head_enqueue_ms", perf_counter() - lm_head_t0)
                    if self.profile_enabled and self.rank == 0:
                        with self._prefetch_profile_lock:
                            self._profile["verify_lm_head_count"] += 1.0
                    if breakdown_sync:
                        lm_head_sync_t0 = perf_counter()
                        torch.cuda.synchronize()
                        self._record_profile("verify_lm_head_sync_ms", perf_counter() - lm_head_sync_t0)
                    return hidden, logits_out
                self._nvtx_push("nano:verify_eager_model")
                try:
                    hidden = self.model(input_ids, positions)
                finally:
                    self._nvtx_pop()
                lm_head_t0 = perf_counter()
                lm_head_timing = self._start_latency_cuda_timing()
                self._nvtx_push("nano:verify_lm_head")
                try:
                    logits_out = F.linear(hidden, self.model.lm_head.weight)
                finally:
                    self._nvtx_pop()
                self._finish_latency_cuda_timing(
                    "verify_lm_head", lm_head_timing
                )
                self._record_profile("verify_lm_head_enqueue_ms", perf_counter() - lm_head_t0)
                if self.profile_enabled and self.rank == 0:
                    with self._prefetch_profile_lock:
                        self._profile["verify_lm_head_count"] += 1.0
                if breakdown_sync:
                    lm_head_sync_t0 = perf_counter()
                    torch.cuda.synchronize()
                    self._record_profile("verify_lm_head_sync_ms", perf_counter() - lm_head_sync_t0)
                return hidden, logits_out

            profile_dir = str(
                getattr(self.config, "verify_torch_profile_dir", "")
                or os.getenv("NANOVLLM_VERIFY_TORCH_PROFILE_DIR", "")
            ).strip()
            capture_verify_profile = (
                bool(profile_dir)
                and self.rank == 0
                and not bool(getattr(self, "_verify_torch_profile_done", False))
            )
            if capture_verify_profile:
                os.makedirs(profile_dir, exist_ok=True)
                from torch.profiler import ProfilerActivity, profile, record_function

                with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=False) as prof:
                    with record_function("nanovllm::verify.forward_actual"):
                        hidden_states, logits = _execute_verify_forward()
                torch.cuda.synchronize()
                _export_torch_profile_summary(
                    prof,
                    profile_dir,
                    "verify_forward",
                    self.rank,
                    {
                        "verify_tokens": int(input_ids.numel()),
                        "used_verify_segment_graph": bool(used_verify_segment_graph),
                        "used_verify_cuda_graph": bool(self._can_use_verify_cudagraph(int(input_ids.numel()))),
                        "verify_cuda_graph_kt_hybrid": bool(
                            getattr(self.config, "verify_cuda_graph_kt_hybrid", False)
                        ),
                    },
                )
                self._verify_torch_profile_done = True
            else:
                hidden_states, logits = _execute_verify_forward()
            verify_moe_profile: dict[str, float] = {}
            if hasattr(self.model, "get_and_reset_heterogeneous_profile") and self.rank == 0:
                verify_moe_profile = self.model.get_and_reset_heterogeneous_profile()
                for key, value in verify_moe_profile.items():
                    value = float(value)
                    self._profile[key] = float(self._profile.get(key, 0.0) + value)
                    self._profile[f"verify_{key}"] = float(self._profile.get(f"verify_{key}", 0.0) + value)
            if self.world_size > 1:
                if self.rank == 0:
                    all_logits = [torch.empty_like(logits) for _ in range(self.world_size)]
                    dist.gather(logits, all_logits, 0)
                    logits = torch.cat(all_logits, dim=-1)
                else:
                    dist.gather(logits, None, 0)
            self._finish_verify_stream_timing(step_id, verify_stream_timing)
            if self.profile_enabled and self.profile_cuda_sync:
                torch.cuda.synchronize()
            verify_forward_ms = (perf_counter() - t0) * 1000.0
            self._record_profile("verify_forward_ms", verify_forward_ms / 1000.0)
            if (
                self.profile_enabled
                and self.rank == 0
                and bool(getattr(self.config, "verify_cuda_graph", False))
            ):
                with self._prefetch_profile_lock:
                    key = (
                        "verify_graph_hit_count"
                        if used_verify_graph
                        else "verify_graph_fallback_count"
                    )
                    self._profile[key] += 1.0
            self._record_verify_length_bucket(
                verify_lengths=verify_lengths,
                token_count=token_count,
                forward_ms=verify_forward_ms,
                used_graph=used_verify_graph,
                moe_profile=verify_moe_profile,
            )
        finally:
            if _dynamic_verify_prefetch_budget_applied and _original_verify_prefetch_max is not None:
                self.config.verify_prefetch_max_per_boundary = _original_verify_prefetch_max
            if verify_layer_prefetch_enabled:
                self.model.set_verify_prefetch_controller(None)
                self._verify_prefetch_active = False
                self._current_verify_prefetch_step_id = -1
            self._set_speculative_execution_mode("normal")

        reset_context()
        if (
            self._dual_queue_prefetch_enabled()
            and prefetch_runtime is not None
            and not used_verify_segment_graph
        ):
            with self._prefetch_runtime_lock:
                prefetch_runtime.discard_verify_round()

        if self.rank != 0:
            return None

        def _record_verify_call(outputs_ready: bool) -> None:
            if not (self.profile_enabled and self.rank == 0):
                return
            total_ms = (perf_counter() - total_t0) * 1000.0
            with self._prefetch_profile_lock:
                deltas = {
                    key: float(self._profile.get(key, 0.0)) - float(_verify_profile_start.get(key, 0.0))
                    for key in verify_delta_keys
                }
                record = {
                    "call_index": int(len(self._verify_call_records)),
                    "step_id": int(step_id),
                    "token_count": int(token_count),
                    "verify_lengths": [int(x) for x in verify_lengths],
                    "seq_count": int(len(seqs)),
                    "bucket": int(verify_bucket),
                    "padding_tokens": int(max(0, verify_bucket - token_count)),
                    "exact_graph_bucket": bool(verify_bucket == token_count),
                    "used_cuda_graph": bool(self._can_use_verify_cudagraph(int(token_count))),
                    "used_kt_hybrid": bool(getattr(self.config, "verify_cuda_graph_kt_hybrid", False)),
                    "used_segment_graph": bool(used_verify_segment_graph),
                    "dynamic_budget_applied": bool(_dynamic_verify_prefetch_budget_applied),
                    "dynamic_budget_value": int(_dynamic_verify_prefetch_budget_value),
                    "forward_ms": float(verify_forward_ms),
                    "total_ms": float(total_ms),
                    "outputs_ready": bool(outputs_ready),
                    "return_logits": bool(return_logits),
                }
                if transfer_profile_snapshot is not None:
                    record["transfer_aware_pre_verify_state"] = (
                        transfer_profile_snapshot
                    )
                    record["draft_original_route_rows"] = list(
                        self._transfer_aware_profile_routes
                    )
                latest_prediction = getattr(
                    self, "_verify_cost_latest_prediction", None
                )
                if isinstance(latest_prediction, dict):
                    record.update(latest_prediction)
                    record["verify_cost_model_mode"] = str(
                        getattr(
                            self.config,
                            "draft_tpot_verify_model_mode",
                            "off",
                        )
                    )
                record.update({f"delta_{key}": value for key, value in deltas.items()})
                routes = float(record.get("delta_verify_cpu_routes_sum", 0.0))
                experts = float(record.get("delta_verify_realized_cpu_expert_count_sum", 0.0))
                active = float(record.get("delta_verify_pre_transfer_active_count_sum", 0.0))
                record["cpu_routes_per_token"] = routes / float(token_count) if token_count > 0 else 0.0
                record["cpu_experts_per_token"] = experts / float(token_count) if token_count > 0 else 0.0
                record["cpu_route_miss_ratio"] = routes / active if active > 0.0 else 0.0
                self._verify_call_records.append(record)

        if self.profile_enabled:
            self._record_profile("run_verify_total_ms", perf_counter() - total_t0)
            self._profile["run_verify_count"] += 1
            self._profile["verify_tokens_in_total"] += int(input_ids.numel())

        verify_outputs = []
        offset = 0
        for length in verify_lengths:
            seq_logits = logits[offset:offset + length]
            offset += length
            if return_logits:
                verify_outputs.append(seq_logits)
            else:
                verify_outputs.append(readback_list(
                    seq_logits.argmax(dim=-1),
                    pinned=getattr(self.config, "cuda_readback_mode", "pageable") == "pinned",
                ))

        if prefetch_runtime is not None and runtime_meta_recorder is not None:
            with self._prefetch_runtime_lock:
                prefetch_runtime.publish_direct_active_ready(step_id=step_id)
            if skip_verify_metadata:
                if self.profile_enabled and self.rank == 0:
                    with self._prefetch_profile_lock:
                        self._profile["verify_metadata_skipped_count"] += 1
                if self._prefetch_runtime_mode() == "draft_segment_indexed":
                    with self._prefetch_runtime_lock:
                        prefetch_runtime.end_draft_iteration()
                _record_verify_call(outputs_ready=not return_logits)
                return verify_outputs
            _used_segment_graph = used_verify_segment_graph
            if _used_segment_graph:
                runtime_meta_recorder.reset()
                self._flush_pending_prefetch_metadata(block=False)
            else:
                _offload_capacity = max(self.verify_graph_bs) if (_use_kt_hybrid and self.verify_graph_bs) else int(input_ids.numel())
                host_buffer_slot, _ = self._acquire_prefetch_host_buffer_slot(
                    mode=_verify_meta_mode,
                    token_capacity=_offload_capacity,
                )
                if host_buffer_slot is not None:
                    enqueue_t0 = perf_counter()
                    handle = runtime_meta_recorder.offload_async(
                        prefetch_runtime.metadata_stream,
                        host_buffer_slot=host_buffer_slot,
                    )
                    enqueue_ms = (perf_counter() - enqueue_t0) * 1000.0
                    self._enqueue_prefetch_metadata(
                        mode=_verify_meta_mode,
                        step_id=step_id,
                        handle=handle,
                        enqueue_ms=enqueue_ms,
                        host_buffer_slot=host_buffer_slot,
                        submit_after_phase=None if self._dual_queue_prefetch_enabled() else "after_verify",
                        record_verify_consumed=bool(
                            getattr(
                                prefetch_runtime,
                                "_consumption_diagnostics_enabled",
                                False,
                            )
                            is True
                        ),
                    )
                runtime_meta_recorder.reset()
                self._flush_pending_prefetch_metadata(block=False)
            if self._prefetch_runtime_mode() == "draft_segment_indexed":
                with self._prefetch_runtime_lock:
                    prefetch_runtime.end_draft_iteration()
        _record_verify_call(outputs_ready=not return_logits)
        return verify_outputs
