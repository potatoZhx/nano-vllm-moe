from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from benchmarks.micro.verify_kt_direct_profile import (
    build_parser,
    capture_prefetch_snapshot,
    collect_fine_profile_counters,
    cuda_profiler_range,
    run,
    select_fine_profile_counters,
)
from nanovllm.engine.profiling import ProfilingMixin, nvtx_range
from nanovllm.config import build_config


QWEN = "/data1/models/Qwen3-30B-A3B"


class _FakeCuda:
    def __init__(self, available=True):
        self._available = available
        self.api = MagicMock()
        self.synchronize = MagicMock()

    def is_available(self):
        return self._available

    def cudart(self):
        return self.api


def test_profile_tool_exposes_torch_nsys_and_nvtx_switches():
    args = build_parser().parse_args(
        [
            "--torch-profile-output",
            "results/profile/trace.json",
            "--torch-profile-row-limit",
            "17",
            "--torch-profile-record-shapes",
            "true",
            "--torch-profile-memory",
            "true",
            "--cuda-profiler-range",
            "true",
            "--nvtx-ranges",
            "true",
        ]
    )
    assert args.torch_profile_output.endswith("trace.json")
    assert args.torch_profile_row_limit == 17
    assert args.torch_profile_record_shapes is True
    assert args.torch_profile_memory is True
    assert args.cuda_profiler_range is True
    assert args.nvtx_ranges is True
    assert args.auto_extend_verify_cuda_graph_buckets is True


def test_profile_tool_accepts_documented_dual_queue_graph_smoke_arguments():
    args = build_parser().parse_args(
        [
            "--model-path", QWEN,
            "--output", "results/profile/profile.json",
            "--output-len", "3",
            "--prefetch-enabled", "true",
            "--prefetch-runtime-kind", "dual_queue",
            "--dual-queue-segment-size", "12",
            "--verify-cuda-graph", "true",
            "--verify-cuda-graph-bucket-steps", "3",
            "--cuda-profiler-range", "true",
            "--nvtx-ranges", "true",
            "--dist-port", "38600",
        ]
    )
    assert args.model_path == QWEN
    assert args.prefetch_enabled is True
    assert args.prefetch_runtime_kind == "dual_queue"
    assert args.verify_cuda_graph is True
    assert args.dist_port == 38600


def test_profile_tool_returns_graph_only_result_without_layer_probe_events():
    args = build_parser().parse_args(
        [
            "--model-path", QWEN,
            "--output-len", "2",
            "--prefetch-enabled", "false",
            "--verify-cuda-graph", "true",
            "--sync-layer-timing", "false",
        ]
    )

    class FakeLLM:
        def __init__(self, *_args, **_kwargs):
            self.model_runner = object()

        def generate(self, *_args, **_kwargs):
            return []

        def get_profile(self, reset=False):
            assert reset is False
            return {
                "spec_run_verify_calls": 2,
                "model_verify_length_buckets": {
                    "1": {"call_count": 2, "graph_hit_rate": 1.0},
                },
            }

    with (
        patch("benchmarks.micro.verify_kt_direct_profile.install_verify_layer_probe"),
        patch("benchmarks.micro.verify_kt_direct_profile.install_model_forward_probe"),
        patch("benchmarks.micro.verify_kt_direct_profile.install_kt_direct_probe"),
        patch("benchmarks.micro.verify_kt_direct_profile.install_prefetch_snapshot_probe"),
        patch("nanovllm.LLM", FakeLLM),
        patch(
            "transformers.AutoConfig.from_pretrained",
            return_value=SimpleNamespace(num_experts=128),
        ),
        patch("torch.cuda.empty_cache"),
    ):
        result = run(args)

    assert result["summary"]["verify_calls"] == 2
    assert result["verify_length_buckets"]["1"]["graph_hit_rate"] == 1.0
    assert "CUDA graph replay" in result["summary"]["note"]


def test_prefetch_snapshot_baseline_makes_single_verify_delta_available():
    runtime = SimpleNamespace(
        get_profile=MagicMock(
            side_effect=[
                {"prefetch_submit_count": 4, "prefetch_completed_count": 3},
                {"prefetch_submit_count": 7, "prefetch_completed_count": 6},
            ]
        )
    )
    runner = SimpleNamespace(_profile={}, prefetch_runtime=runtime)
    first = capture_prefetch_snapshot(runner)
    second = capture_prefetch_snapshot(runner)
    assert second["prefetch_submit"] - first["prefetch_submit"] == 3
    assert second["prefetch_completed"] - first["prefetch_completed"] == 3


def test_fine_profile_artifact_keeps_only_detailed_metrics():
    selected = select_fine_profile_counters(
        {
            "direct_active_prefetch_commit_ms": 1.25,
            "dual_queue_verify_submit_call_count": 2,
            "dual_queue_verify_segment_compute_ms": 3.5,
            "unrelated_counter": 99,
        }
    )
    assert selected == {
        "direct_active_prefetch_commit_ms": 1.25,
        "dual_queue_verify_segment_compute_ms": 3.5,
        "dual_queue_verify_submit_call_count": 2,
    }


def test_fine_profile_collection_merges_prefetch_runtime_counters():
    runtime = SimpleNamespace(
        get_profile=MagicMock(
            return_value={
                "dual_queue_verify_submit_call_count": 4,
                "direct_active_prefetch_commit_ms": 0.75,
            }
        )
    )
    runner = SimpleNamespace(prefetch_runtime=runtime)
    selected = collect_fine_profile_counters(
        runner,
        {"dual_queue_verify_segment_compute_count": 7},
    )
    assert selected == {
        "direct_active_prefetch_commit_ms": 0.75,
        "dual_queue_verify_segment_compute_count": 7,
        "dual_queue_verify_submit_call_count": 4,
    }


def test_engine_trace_options_require_profile_and_are_file_driven():
    with pytest.raises(AssertionError, match="require engine_profile"):
        build_config(
            QWEN,
            config="generic",
            profile_nvtx_ranges=True,
        )
    config, resolution = build_config(
        QWEN,
        config="generic",
        engine_profile=True,
        perf_profile_level="detailed",
        profile_nvtx_ranges=True,
        draft_torch_profile_dir="results/profile/draft",
        verify_torch_profile_dir="results/profile/verify",
    )
    assert config.profile_nvtx_ranges is True
    assert config.perf_profile_level == "detailed"
    assert resolution.sources["verify_torch_profile_dir"] == "override"


def test_cuda_profiler_range_stops_and_synchronizes_after_failure():
    fake_cuda = _FakeCuda()
    fake_torch = SimpleNamespace(cuda=fake_cuda)
    with pytest.raises(RuntimeError, match="boom"):
        with cuda_profiler_range(fake_torch, True):
            raise RuntimeError("boom")
    fake_cuda.api.cudaProfilerStart.assert_called_once_with()
    fake_cuda.synchronize.assert_called_once_with()
    fake_cuda.api.cudaProfilerStop.assert_called_once_with()


def test_cuda_profiler_range_is_noop_when_disabled():
    fake_cuda = _FakeCuda()
    fake_torch = SimpleNamespace(cuda=fake_cuda)
    with cuda_profiler_range(fake_torch, False):
        pass
    fake_cuda.api.cudaProfilerStart.assert_not_called()
    fake_cuda.api.cudaProfilerStop.assert_not_called()


class _NvtxTarget(ProfilingMixin):
    def __init__(self, enabled):
        self._nvtx_ranges_enabled = enabled

    @nvtx_range("nano:test")
    def invoke(self, fail=False):
        if fail:
            raise RuntimeError("boom")
        return 7


def test_nvtx_range_is_balanced_and_exception_safe():
    target = _NvtxTarget(True)
    with (
        patch("nanovllm.engine.profiling.torch.cuda.is_available", return_value=True),
        patch("nanovllm.engine.profiling.torch.cuda.nvtx.range_push") as push,
        patch("nanovllm.engine.profiling.torch.cuda.nvtx.range_pop") as pop,
    ):
        assert target.invoke() == 7
        with pytest.raises(RuntimeError, match="boom"):
            target.invoke(fail=True)
    assert push.call_args_list[0].args == ("nano:test",)
    assert push.call_count == pop.call_count == 2


def test_nvtx_disabled_path_emits_no_ranges():
    target = _NvtxTarget(False)
    with (
        patch("nanovllm.engine.profiling.torch.cuda.is_available", return_value=True),
        patch("nanovllm.engine.profiling.torch.cuda.nvtx.range_push") as push,
    ):
        assert target.invoke() == 7
    push.assert_not_called()
