import torch
import pytest

from benchmarks.eval_tpot.cases import build_cases
from benchmarks.eval_tpot.config import parse_args
from benchmarks.eval_tpot.runtime import build_llm_kwargs
from nanovllm.config import build_config
from nanovllm.config.cli import parse_and_resolve
from nanovllm.expert.cache import LayerExpertCache


QWEN = "/data1/models/Qwen3-30B-A3B"


def _build_cache(device: torch.device, *, scalar_copy: bool) -> LayerExpertCache:
    return LayerExpertCache(
        num_experts=6,
        slots_per_layer=2,
        gate_up_shape=(4, 4),
        down_shape=(4, 2),
        device=device,
        dtype=torch.float32,
        cpu_expert_pool={},
        enable_prefetch=True,
        device_lut_scalar_copy=scalar_copy,
    )


def _commit(cache: LayerExpertCache, slot_idx: int, expert_idx: int) -> None:
    reservation = cache.reserve_active_slot_for_prefetch_deferred(
        layer_idx=0,
        active_slot_idx=slot_idx,
        expert_idx=expert_idx,
    )
    assert reservation is not None
    event = cache.begin_async_put_to_active(
        reservation=reservation,
        gate_up_cpu=torch.full((4, 4), float(expert_idx)),
        down_cpu=torch.full((4, 2), float(expert_idx)),
        stream=None,
    )
    event.synchronize()
    assert cache.commit_deferred_active_prefetch(reservation) is not None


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
    )


def _run_sequence(device: torch.device, *, scalar_copy: bool):
    cache = _build_cache(device, scalar_copy=scalar_copy)
    cache.put_to_slot(0, 0, torch.ones(4, 4), torch.ones(4, 2))
    cache.put_to_slot(1, 1, torch.ones(4, 4), torch.ones(4, 2))
    _commit(cache, 0, 3)
    _commit(cache, 1, 0)
    return cache, _state(cache)


def test_cpu_scalar_copy_state_matches_legacy_publication():
    _, legacy = _run_sequence(torch.device("cpu"), scalar_copy=False)
    cache, scalar = _run_sequence(torch.device("cpu"), scalar_copy=True)
    assert scalar == legacy
    assert cache.device_lut_scalar_copy is True


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_cuda_scalar_sources_survive_async_publication_lifecycle():
    device = torch.device("cuda")
    _, legacy = _run_sequence(device, scalar_copy=False)
    cache = _build_cache(device, scalar_copy=True)
    source_ptrs = (
        cache._expert_id_values_device.data_ptr(),
        cache._slot_id_values_device.data_ptr(),
        cache._neg_one_i64_device.data_ptr(),
        cache._bool_true_device.data_ptr(),
        cache._bool_false_device.data_ptr(),
    )
    cache.put_to_slot(0, 0, torch.ones(4, 4), torch.ones(4, 2))
    cache.put_to_slot(1, 1, torch.ones(4, 4), torch.ones(4, 2))
    publish_stream = torch.cuda.Stream(device=device)
    with torch.cuda.stream(publish_stream):
        _commit(cache, 0, 3)
        _commit(cache, 1, 0)
        finished = torch.cuda.Event()
        finished.record(publish_stream)
    finished.synchronize()
    assert _state(cache) == legacy
    assert source_ptrs == (
        cache._expert_id_values_device.data_ptr(),
        cache._slot_id_values_device.data_ptr(),
        cache._neg_one_i64_device.data_ptr(),
        cache._bool_true_device.data_ptr(),
        cache._bool_false_device.data_ptr(),
    )


def test_config_cli_and_benchmark_wiring(tmp_path):
    config, _ = build_config(
        QWEN,
        config="generic",
        device_lut_scalar_copy=True,
    )
    assert config.device_lut_scalar_copy is True

    _, resolution = parse_and_resolve(
        [
            "--model",
            QWEN,
            "--config",
            "generic",
            "--device-lut-scalar-copy",
            "true",
        ]
    )
    assert resolution.values["device_lut_scalar_copy"] is True

    args = parse_args(
        [
            "--output-dir",
            str(tmp_path),
            "--optimized-config",
            "none",
            "--device-lut-scalar-copy",
            "true",
        ]
    )
    case = build_cases(args)[0]
    kwargs = build_llm_kwargs(args, case, 0, num_experts=128)
    assert kwargs["device_lut_scalar_copy"] is True


def test_scalar_copy_and_fused_lut_are_mutually_exclusive(tmp_path):
    with pytest.raises(ValueError, match="mutually exclusive"):
        build_config(
            QWEN,
            config="generic",
            device_lut_scalar_copy=True,
            fused_cache_lut_updates=True,
        )

    with pytest.raises(ValueError, match="mutually exclusive"):
        parse_args(
            [
                "--output-dir",
                str(tmp_path),
                "--optimized-config",
                "none",
                "--device-lut-scalar-copy",
                "true",
                "--fused-cache-lut-updates",
                "true",
            ]
        )

    with pytest.raises(ValueError, match="mutually exclusive"):
        LayerExpertCache(
            num_experts=4,
            slots_per_layer=2,
            gate_up_shape=(2, 2),
            down_shape=(2, 2),
            device=torch.device("cpu"),
            dtype=torch.float32,
            fused_lut_updates=True,
            device_lut_scalar_copy=True,
        )
