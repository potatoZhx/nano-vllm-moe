import threading
from types import SimpleNamespace
from unittest.mock import MagicMock, call

import pytest

from benchmarks.eval_tpot.cases import build_cases
from benchmarks.eval_tpot.config import parse_args
from benchmarks.eval_tpot.runtime import build_llm_kwargs
from nanovllm.config import build_config
from nanovllm.config.cli import parse_and_resolve
from nanovllm.engine.model_runner import ModelRunner
from nanovllm.expert.runtime_meta import ModelRuntimeMetaRecorder


QWEN = "/data1/models/Qwen3-30B-A3B"


def _runner(*, graph_size: int, metadata_size: int, runtime_kind="dual_queue"):
    runner = object.__new__(ModelRunner)
    runner.config = SimpleNamespace(
        verify_cuda_graph_kt_hybrid=True,
        verify_prefetch_segment_size=12,
        verify_graph_segment_size_override=graph_size,
        verify_metadata_segment_size=metadata_size,
        prefetch_runtime_kind=runtime_kind,
        spec_verify_miss_policy="cpu",
        hf_config=SimpleNamespace(num_hidden_layers=48),
    )
    runner.profile_enabled = False
    runner.rank = 0
    runner._verify_segment_metadata_enqueued_step_id = -1
    runner._enqueue_verify_segment_metadata = MagicMock()
    runner.prefetch_runtime = MagicMock()
    runner.runtime_meta_recorder = MagicMock()
    return runner


def test_full_graph_uses_independent_logical_metadata_boundaries():
    runner = _runner(graph_size=48, metadata_size=12)

    assert ModelRunner._verify_segment_boundaries(runner) == [(0, 48)]
    assert ModelRunner._verify_metadata_segment_boundaries(runner) == [
        (0, 12),
        (12, 24),
        (24, 36),
        (36, 48),
    ]
    assert ModelRunner._enqueue_full_graph_verify_segment_metadata(
        runner,
        step_id=7,
        token_capacity=16,
    )
    assert runner._enqueue_verify_segment_metadata.call_args_list == [
        call(step_id=7, token_capacity=16, layer_start_idx=0, layer_end_idx=12, is_last_segment=False),
        call(step_id=7, token_capacity=16, layer_start_idx=12, layer_end_idx=24, is_last_segment=False),
        call(step_id=7, token_capacity=16, layer_start_idx=24, layer_end_idx=36, is_last_segment=False),
        call(step_id=7, token_capacity=16, layer_start_idx=36, layer_end_idx=48, is_last_segment=True),
    ]
    assert runner._verify_segment_metadata_enqueued_step_id == 7


def test_segmented_graph_retains_existing_segment_lifecycle():
    runner = _runner(graph_size=24, metadata_size=12)
    assert ModelRunner._verify_segment_boundaries(runner) == [(0, 24), (24, 48)]
    assert not ModelRunner._enqueue_full_graph_verify_segment_metadata(
        runner,
        step_id=3,
        token_capacity=16,
    )
    runner._enqueue_verify_segment_metadata.assert_not_called()


def test_full_graph_metadata_completes_dual_queue_round_once():
    runner = _runner(graph_size=48, metadata_size=12)
    runner.prefetch_runtime = MagicMock()
    runner._prefetch_runtime_lock = threading.RLock()

    ModelRunner._complete_full_graph_verify_round(
        runner,
        metadata_enqueued=True,
        step_id=9,
    )
    runner.prefetch_runtime.complete_verify_round.assert_called_once_with(step_id=9)

    runner.prefetch_runtime.reset_mock()
    ModelRunner._complete_full_graph_verify_round(
        runner,
        metadata_enqueued=False,
        step_id=10,
    )
    runner.prefetch_runtime.complete_verify_round.assert_not_called()


def test_verify_host_pool_is_sized_from_metadata_segments():
    recorder = object.__new__(ModelRuntimeMetaRecorder)
    recorder.host_buffer_pool_size = 3
    recorder.draft_segment_host_buffer_pool_size = 0
    recorder.num_layers = 48
    recorder.config = SimpleNamespace(
        verify_prefetch_segment_size=48,
        verify_metadata_segment_size=12,
    )
    assert recorder.target_host_buffer_pool_size("verify_kt_hybrid", 16) == 6


def test_config_cli_and_benchmark_wiring(tmp_path):
    default, _ = build_config(QWEN, config="generic")
    assert default.verify_graph_segment_size_override == 0
    assert default.verify_metadata_segment_size == 0
    enabled, _ = build_config(
        QWEN,
        config="generic",
        verify_graph_segment_size_override=48,
        verify_metadata_segment_size=12,
    )
    assert enabled.verify_graph_segment_size_override == 48
    assert enabled.verify_metadata_segment_size == 12

    _, resolution = parse_and_resolve(
        [
            "--model",
            QWEN,
            "--config",
            "generic",
            "--verify-graph-segment-size-override",
            "48",
            "--verify-metadata-segment-size",
            "12",
        ]
    )
    assert resolution.values["verify_metadata_segment_size"] == 12

    args = parse_args(
        [
            "--output-dir",
            str(tmp_path),
            "--optimized-config",
            "none",
            "--verify-graph-segment-size-override",
            "48",
            "--verify-metadata-segment-size",
            "12",
        ]
    )
    kwargs = build_llm_kwargs(args, build_cases(args)[0], 0, num_experts=128)
    assert kwargs["verify_graph_segment_size_override"] == 48
    assert kwargs["verify_metadata_segment_size"] == 12


@pytest.mark.parametrize(
    "overrides",
    [
        {"verify_graph_segment_size_override": 48},
        {"verify_metadata_segment_size": 12},
        {"verify_graph_segment_size_override": -1, "verify_metadata_segment_size": 12},
    ],
)
def test_invalid_segment_overrides_are_rejected(overrides):
    with pytest.raises((ValueError, AssertionError)):
        build_config(QWEN, config="generic", **overrides)
