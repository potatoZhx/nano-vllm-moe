from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from benchmarks.eval_tpot.cases import build_cases
from benchmarks.eval_tpot.config import parse_args
from benchmarks.eval_tpot.runtime import build_llm_kwargs
from nanovllm.config import build_config
from nanovllm.config.cli import parse_and_resolve
from nanovllm.expert.cache import LayerExpertCache
from nanovllm.expert.prefetcher import PrefetchRuntime
from nanovllm.expert.prefetcher.indexes import PrefetchTicket
from nanovllm.scheduling.cache_strategy import create_cache_strategy
from nanovllm.scheduling.prefetch_strategy import create_prefetch_strategy


QWEN = "/data1/models/Qwen3-30B-A3B"


class _ReadyEvent:
    def __init__(self, ready: bool):
        self.ready = bool(ready)

    def query(self) -> bool:
        return self.ready

    def synchronize(self) -> None:
        return


def _cache(device: torch.device) -> LayerExpertCache:
    cache = LayerExpertCache(
        num_experts=6,
        slots_per_layer=2,
        gate_up_shape=(2, 2),
        down_shape=(2, 2),
        device=device,
        dtype=torch.float32,
        enable_prefetch=True,
    )
    cache.put_to_slot(0, 0, torch.zeros(2, 2), torch.zeros(2, 2))
    cache.put_to_slot(1, 1, torch.ones(2, 2), torch.ones(2, 2))
    return cache


def _state(cache: LayerExpertCache) -> tuple:
    if cache.expert_to_slot_lut.is_cuda:
        torch.cuda.synchronize(cache.expert_to_slot_lut.device)
    return (
        list(cache.slot_to_expert),
        dict(cache.expert_to_slot),
        cache.slot_to_expert_lut.cpu().tolist(),
        cache.expert_to_slot_lut.cpu().tolist(),
        cache.cached_expert_mask.cpu().tolist(),
        cache.cached_expert_mask_host.tolist(),
        list(cache.active_slot_pending_expert),
        cache.gate_up_buffer.cpu().tolist(),
        cache.down_buffer.cpu().tolist(),
    )


def _commit_sequence(device: torch.device, *, batched: bool) -> tuple:
    cache = _cache(device)
    updates: list[tuple[int, int, int]] = []
    # Slot 0 is evicted twice; expert 2 is then remapped after that eviction.
    for slot_idx, expert_idx in ((0, 2), (0, 3), (1, 2)):
        reservation = cache.reserve_active_slot_for_prefetch_deferred(
            layer_idx=0,
            active_slot_idx=slot_idx,
            expert_idx=expert_idx,
        )
        assert reservation is not None
        weights = torch.full((2, 2), float(expert_idx))
        cache.begin_async_put_to_active(reservation, weights, weights, None).synchronize()
        if batched:
            published = cache.commit_deferred_active_prefetch_host_only(
                reservation
            )
            updates.append(
                (slot_idx, expert_idx, int(reservation.prev_expert))
            )
        else:
            published = cache.commit_deferred_active_prefetch(reservation)
        assert published is not None
    if batched:
        cache.apply_deferred_active_prefetch_device_updates(updates)
    return _state(cache)


def _config(*, batched: bool) -> SimpleNamespace:
    return SimpleNamespace(
        batch_deferred_publish=batched,
        prefetch_transfer_stream_count=1,
        draft_prefetch_frontier_granularity="segment",
        draft_prefetch_segment_size=2,
        verify_prefetch_segment_size=2,
        prefetch_step_budget=4,
        engine_profile=False,
        spec_profile=False,
        transfer_aware_profile=False,
    )


def _runtime(cache: LayerExpertCache, *, batched: bool) -> PrefetchRuntime:
    config = _config(batched=batched)
    return PrefetchRuntime(
        config=config,
        layer_caches={0: cache},
        cpu_expert_pool={0: {}},
        cache_strategy=create_cache_strategy("lru"),
        prefetch_strategy=create_prefetch_strategy("noop", config),
        runtime_meta_recorder=SimpleNamespace(),
    )


def _ticket(reservation, *, expert_idx: int, ready: bool) -> PrefetchTicket:
    return PrefetchTicket(
        step_id=1,
        layer_idx=0,
        expert_idx=expert_idx,
        source="verify_segment",
        staging_slot_idx=-1,
        staging_generation=-1,
        submit_ts_ms=0.0,
        ready_event=_ReadyEvent(ready),
        direct_active=True,
        active_slot_idx=reservation.active_slot_idx,
        active_generation=reservation.generation,
        active_slot_prev_expert=reservation.prev_expert,
    )


def test_cpu_batched_updates_match_ticket_order_with_repeated_eviction_and_remap():
    sequential = _commit_sequence(torch.device("cpu"), batched=False)
    batched = _commit_sequence(torch.device("cpu"), batched=True)
    assert batched == sequential
    assert batched[0] == [3, 2]
    assert batched[1] == {3: 0, 2: 1}


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_cuda_batched_updates_match_ticket_order():
    device = torch.device("cuda")
    assert _commit_sequence(device, batched=True) == _commit_sequence(
        device,
        batched=False,
    )


def test_runtime_batches_ready_tickets_once_per_layer_on_cpu():
    with patch(
        "nanovllm.expert.prefetcher.base.torch.cuda.is_available",
        return_value=False,
    ):
        cache = _cache(torch.device("cpu"))
        runtime = _runtime(cache, batched=True)
    reservations = [
        cache.reserve_active_slot_for_prefetch_deferred(0, 0, 2),
        cache.reserve_active_slot_for_prefetch_deferred(0, 1, 3),
    ]
    assert all(reservation is not None for reservation in reservations)
    for reservation in reservations:
        weights = torch.full((2, 2), float(reservation.expert_idx))
        cache.begin_async_put_to_active(reservation, weights, weights, None).synchronize()
        ticket = _ticket(
            reservation,
            expert_idx=reservation.expert_idx,
            ready=True,
        )
        runtime.inflight[(0, reservation.expert_idx)] = ticket

    original_apply = cache.apply_deferred_active_prefetch_device_updates
    with patch.object(cache, "apply_deferred_active_prefetch_device_updates") as apply:
        apply.side_effect = original_apply
        assert runtime.publish_direct_active_ready(step_id=1) == 2
        apply.assert_called_once()

    assert _state(cache)[0] == [2, 3]
    assert runtime.inflight == {}


def test_runtime_with_no_ready_ticket_does_not_publish():
    with patch(
        "nanovllm.expert.prefetcher.base.torch.cuda.is_available",
        return_value=False,
    ):
        cache = _cache(torch.device("cpu"))
        runtime = _runtime(cache, batched=True)
    reservation = cache.reserve_active_slot_for_prefetch_deferred(0, 0, 2)
    assert reservation is not None
    ticket = _ticket(reservation, expert_idx=2, ready=False)
    runtime.inflight[(0, 2)] = ticket
    before = _state(cache)

    with patch.object(
        cache,
        "apply_deferred_active_prefetch_device_updates",
    ) as apply:
        assert runtime.publish_direct_active_ready(step_id=1) == 0
        apply.assert_not_called()

    assert _state(cache) == before
    assert runtime.inflight == {(0, 2): ticket}


def test_config_cli_benchmark_wiring_and_default(tmp_path):
    default_config, _ = build_config(QWEN, config="generic")
    assert default_config.batch_deferred_publish is False

    config, _ = build_config(
        QWEN,
        config="generic",
        batch_deferred_publish=True,
    )
    assert config.batch_deferred_publish is True

    _, resolution = parse_and_resolve(
        [
            "--model",
            QWEN,
            "--config",
            "generic",
            "--batch-deferred-publish",
            "true",
        ]
    )
    assert resolution.values["batch_deferred_publish"] is True

    args = parse_args(
        [
            "--output-dir",
            str(tmp_path),
            "--optimized-config",
            "none",
            "--batch-deferred-publish",
            "true",
        ]
    )
    kwargs = build_llm_kwargs(args, build_cases(args)[0], 0, num_experts=128)
    assert kwargs["batch_deferred_publish"] is True


@pytest.mark.parametrize(
    "other_mode",
    ["device_lut_scalar_copy", "fused_cache_lut_updates"],
)
def test_batch_mode_rejects_other_publication_modes(tmp_path, other_mode):
    with pytest.raises(ValueError, match="mutually exclusive"):
        build_config(
            QWEN,
            config="generic",
            batch_deferred_publish=True,
            **{other_mode: True},
        )

    other_cli = {
        "device_lut_scalar_copy": "--device-lut-scalar-copy",
        "fused_cache_lut_updates": "--fused-cache-lut-updates",
    }[other_mode]
    with pytest.raises(ValueError, match="mutually exclusive"):
        parse_args(
            [
                "--output-dir",
                str(tmp_path),
                "--optimized-config",
                "none",
                "--batch-deferred-publish",
                "true",
                other_cli,
                "true",
            ]
        )
