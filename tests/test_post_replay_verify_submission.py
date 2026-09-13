from __future__ import annotations

import threading
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

from nanovllm.config import Config
from nanovllm.config.cli import build_parser
from nanovllm.engine.model_runner import ModelRunner
from nanovllm.utils.context import reset_context, set_context


def _build_config(**kwargs) -> Config:
    fake_hf = SimpleNamespace(max_position_embeddings=4096, num_hidden_layers=48)
    with patch("nanovllm.config.os.path.isdir", return_value=True), patch(
        "nanovllm.config.AutoConfig.from_pretrained",
        return_value=fake_hf,
    ):
        return Config(model="/fake/model", **kwargs)


def test_config_and_cli_are_opt_in() -> None:
    cfg = _build_config(enable_heterogeneous=True, inference_mode="spec")
    assert cfg.dual_queue_verify_submit_after_replay is False
    assert cfg.dual_queue_timing_block is False

    args = build_parser().parse_args(
        [
            "--dual-queue-verify-submit-after-replay",
            "true",
            "--dual-queue-timing-block",
            "true",
        ]
    )
    assert args.dual_queue_verify_submit_after_replay is True
    assert args.dual_queue_timing_block is True


@pytest.mark.parametrize(
    "field",
    ["dual_queue_verify_submit_after_replay", "dual_queue_timing_block"],
)
def test_scheduling_controls_require_dual_queue(field: str) -> None:
    with pytest.raises(ValueError, match="require prefetch_runtime_kind='dual_queue'"):
        _build_config(
            enable_heterogeneous=True,
            inference_mode="spec",
            **{field: True},
        )


def test_dual_queue_accepts_both_scheduling_controls() -> None:
    cfg = _build_config(
        enable_heterogeneous=True,
        inference_mode="spec",
        prefetch_runtime_kind="dual_queue",
        cpu_expert_backend="kt_direct",
        spec_verify_miss_policy="cpu",
        dual_queue_verify_submit_after_replay=True,
        dual_queue_timing_block=True,
    )
    assert cfg.dual_queue_verify_submit_after_replay is True
    assert cfg.dual_queue_timing_block is True


def _segment_replay_order(*, submit_after_replay: bool, predictive: bool = False) -> tuple[list[str], MagicMock, ModelRunner]:
    order: list[str] = []
    runner = object.__new__(ModelRunner)
    runner.config = SimpleNamespace(
        verify_prefetch_visible_budget_ms=3.0,
        prefetch_runtime_kind="dual_queue",
        dual_queue_verify_submit_after_replay=submit_after_replay,
        dual_queue_timing_block=False,
        spec_verify_miss_policy="cache_fill_no_cpu",
    )
    runner.verify_graph_bs = [4]
    graph0 = MagicMock()
    graph1 = MagicMock()
    graph0.replay.side_effect = lambda: order.append("replay:0")
    graph1.replay.side_effect = lambda: order.append("replay:1")
    runner.verify_kt_hybrid_segment_graphs = {4: [graph0, graph1]}
    runner.verify_kt_hybrid_segment_boundaries = {4: [(0, 2), (2, 4)]}
    runner.verify_graph_vars = {
        "input_ids": torch.zeros(4, dtype=torch.int64),
        "positions": torch.zeros(4, dtype=torch.int64),
        "cu_seqlens_q": torch.zeros(2, dtype=torch.int32),
        "cu_seqlens_k": torch.zeros(2, dtype=torch.int32),
        "slot_mapping": torch.full((4,), -1, dtype=torch.int32),
        "block_tables": torch.zeros(1, 2, dtype=torch.int32),
        "hidden_states": torch.zeros(4, 8),
    }
    runner._select_verify_bucket = MagicMock(return_value=4)
    runner.runtime_meta_recorder = None
    runner._prefetch_runtime_lock = threading.RLock()
    runner._prefetch_profile_lock = threading.RLock()
    runner._nvtx_ranges_enabled = False
    runner.profile_enabled = False
    runner.rank = 0
    runner._record_profile = MagicMock()
    runner._start_dual_queue_segment_timing = MagicMock(return_value=None)
    runner._end_dual_queue_segment_timing = MagicMock(
        side_effect=lambda _phase, segment_id, _start: order.append(
            f"timing_end:{segment_id}"
        )
    )
    runner._poll_dual_queue_segment_timings = MagicMock()

    runtime = MagicMock()
    runtime.on_verify_segment_start.side_effect = (
        lambda *, segment_id, **_kwargs: order.append(f"segment_start:{segment_id}")
    )
    runtime.submit_verify_segment_prefetch.side_effect = (
        lambda *, target_segment_id, **_kwargs: order.append(
            f"submit:{target_segment_id}"
        )
    )
    runtime.complete_verify_round.side_effect = (
        lambda **_kwargs: order.append("complete")
    )
    runner.prefetch_runtime = runtime
    if predictive:
        runner.config.prefetch_runtime_kind = "predictive"
        runner.config.predictive_next_segment = True
        runner.config.predictive_segment_fence = True
        runner.config.predictive_target_wait = True
        runner.config.predictive_verify_submit_after_replay = submit_after_replay
        runtime.publish_direct_active_ready.side_effect = lambda **kwargs: order.append("publish")
        runtime.prepare_segment_prefetch.side_effect = lambda phase, segment, bucket: order.append(f"boundary:{segment}")
        runtime.submit_verify_segment_prefetch.side_effect = lambda *, target_layer_start, **kwargs: order.append(f"submit:{target_layer_start // 2}")

    set_context(
        True,
        cu_seqlens_q=torch.tensor([0, 2], dtype=torch.int32),
        cu_seqlens_k=torch.tensor([0, 2], dtype=torch.int32),
        max_seqlen_q=2,
        max_seqlen_k=8,
        slot_mapping=torch.tensor([0, 1], dtype=torch.int32),
        block_tables=torch.zeros(1, 2, dtype=torch.int32),
    )
    try:
        ModelRunner._run_verify_with_kt_hybrid_segment_graph(
            runner,
            torch.tensor([1, 2], dtype=torch.int64),
            torch.tensor([0, 1], dtype=torch.int64),
            step_id=17,
        )
    finally:
        reset_context()
    return order, runtime, runner


def test_predictive_post_replay_keeps_publication_and_fence_before_graph():
    order, runtime, runner = _segment_replay_order(submit_after_replay=True, predictive=True)
    assert order == ["publish", "boundary:0", "replay:0", "timing_end:0", "submit:1",
                     "publish", "boundary:1", "replay:1", "timing_end:1", "submit:0"]


def test_post_replay_submission_order_and_round_lifecycle() -> None:
    order, runtime, runner = _segment_replay_order(submit_after_replay=True)
    assert order == [
        "segment_start:0",
        "replay:0",
        "timing_end:0",
        "submit:1",
        "segment_start:1",
        "replay:1",
        "timing_end:1",
        "submit:0",
        "complete",
    ]
    assert runtime.submit_verify_segment_prefetch.call_count == 2
    runtime.complete_verify_round.assert_called_once_with(step_id=17)
    assert runner._poll_dual_queue_segment_timings.call_count == 2
    assert all(
        call.kwargs == {"block": False}
        for call in runner._poll_dual_queue_segment_timings.call_args_list
    )


def test_disabled_mode_retains_pre_replay_submission_order() -> None:
    order, runtime, _runner = _segment_replay_order(submit_after_replay=False)
    assert order == [
        "segment_start:0",
        "submit:1",
        "replay:0",
        "timing_end:0",
        "segment_start:1",
        "submit:0",
        "replay:1",
        "timing_end:1",
        "complete",
    ]
    assert runtime.submit_verify_segment_prefetch.call_count == 2


@pytest.mark.parametrize(
    ("runtime_kind", "timing_block", "reset", "expected"),
    [
        ("dual_queue", False, False, False),
        ("dual_queue", True, False, True),
        ("dual_queue", False, True, True),
        ("predictive", False, False, True),
    ],
)
def test_timing_block_policy(
    runtime_kind: str,
    timing_block: bool,
    reset: bool,
    expected: bool,
) -> None:
    runner = object.__new__(ModelRunner)
    runner.config = SimpleNamespace(
        prefetch_runtime_kind=runtime_kind,
        dual_queue_timing_block=timing_block,
    )
    assert runner._dual_queue_timing_flush_block(reset=reset) is expected


def test_profile_collection_uses_timing_block_without_blocking_metadata() -> None:
    runner = object.__new__(ModelRunner)
    runner.config = SimpleNamespace(
        prefetch_runtime_kind="dual_queue",
        dual_queue_timing_block=True,
        verify_cuda_graph_bucket_steps=[],
    )
    runner.rank = 0
    runner.profile_enabled = False
    runner.prefetch_runtime = None
    runner._poll_dual_queue_segment_timings = MagicMock()
    runner._flush_pending_prefetch_metadata = MagicMock()
    runner._wait_for_verify_boundary_prefetch_drain = MagicMock()

    runner.get_profile(reset=False)

    runner._poll_dual_queue_segment_timings.assert_called_once_with(block=True)
    runner._flush_pending_prefetch_metadata.assert_called_once_with(block=False)


def test_blocking_timing_poll_drains_existing_cuda_event_pair() -> None:
    runner = object.__new__(ModelRunner)
    runner.profile_enabled = False
    runner.rank = 0
    runtime = MagicMock()
    runner.prefetch_runtime = runtime
    start = MagicMock()
    end = MagicMock()
    end.query.return_value = False
    start.elapsed_time.return_value = 2.75
    runner._dual_queue_segment_timing_events = [("verify", 3, start, end)]

    runner._poll_dual_queue_segment_timings(block=False)
    assert runner._dual_queue_segment_timing_events == [
        ("verify", 3, start, end)
    ]
    runtime.record_segment_compute_ms.assert_not_called()

    runner._poll_dual_queue_segment_timings(block=True)
    end.synchronize.assert_called_once_with()
    runtime.record_segment_compute_ms.assert_called_once_with("verify", 3, 2.75)
    assert runner._dual_queue_segment_timing_events == []


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_real_cuda_event_lifecycle_is_drained_by_blocking_poll() -> None:
    runner = object.__new__(ModelRunner)
    runner.config = SimpleNamespace(prefetch_runtime_kind="dual_queue")
    runner.profile_enabled = False
    runner.rank = 0
    runner.prefetch_runtime = MagicMock()
    runner._dual_queue_segment_timing_events = []

    start = runner._start_dual_queue_segment_timing()
    torch.ones(256, device="cuda").mul_(2.0)
    runner._end_dual_queue_segment_timing("verify", 1, start)

    assert len(runner._dual_queue_segment_timing_events) == 1
    runner._poll_dual_queue_segment_timings(block=True)
    runner.prefetch_runtime.record_segment_compute_ms.assert_called_once()
    phase, segment_id, elapsed_ms = (
        runner.prefetch_runtime.record_segment_compute_ms.call_args.args
    )
    assert phase == "verify"
    assert segment_id == 1
    assert elapsed_ms >= 0.0
    assert runner._dual_queue_segment_timing_events == []
