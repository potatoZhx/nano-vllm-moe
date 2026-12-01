"""Deadline feedback must reflect device time and preserve per-source isolation."""
from unittest.mock import MagicMock, patch

import pytest
import torch

from test_prefetch_cost_calibration import runtime


def calibrated():
    rt = runtime()
    rt._transfer_calibration = {"expert_transfer_ms": .4}
    rt._calibrated_publication_ms = .1
    rt.config.predictive_budget_ema_alpha = .5
    return rt


def test_launch_and_transfer_feedback_change_only_the_observed_bucket_segment():
    rt = calibrated()
    key = ('verify', 5, 0)
    before = rt.adaptive_verify_budget_ms(key, 10, .8)
    rt.observe_adaptive_verify_feedback(key, source_ms=10, launch_ms=2, transfer_ms=6,
                                       submitted=10, capacity=16)
    assert rt.adaptive_verify_budget_ms(key, 10, .8) < before
    assert rt.adaptive_verify_budget_ms(('verify', 2, 0), 10, .8) == before
    assert rt.adaptive_verify_budget_ms(('verify', 5, 1), 10, .8) == before
    for _ in range(5):
        rt.observe_adaptive_verify_feedback(key, source_ms=10, launch_ms=0, transfer_ms=2,
                                           submitted=10, capacity=10)
    assert rt.adaptive_verify_budget_ms(key, 10, .8) > before


def test_actual_deadline_overrun_backs_off_and_saturated_success_recovers():
    rt = calibrated()
    key = ('verify', 5, 0)
    rt.observe_adaptive_verify_feedback(key, source_ms=3, launch_ms=1, transfer_ms=3,
                                       submitted=5, capacity=5)
    state = rt._verify_budget_state(key)
    assert state.multiplier == .8 and state.late_count == 1
    assert state.dma_late_count == 1
    assert rt.get_profile()['predictive_adaptive_verify_deadline_miss_count'] == 1
    for _ in range(8):
        rt.observe_adaptive_verify_feedback(key, source_ms=10, launch_ms=0, transfer_ms=1,
                                           submitted=2, capacity=5)
    assert state.multiplier == .8  # Candidate exhaustion is not a capacity success.
    for _ in range(4):
        rt.observe_adaptive_verify_feedback(key, source_ms=10, launch_ms=0, transfer_ms=2,
                                           submitted=5, capacity=5)
    assert state.multiplier == pytest.approx(.85)


def test_remaining_admission_overlaps_cpu_and_dma_and_stops_after_source_end():
    rt = calibrated()
    end = MagicMock()
    end.query.return_value = False
    rt._adaptive_verify_batch = dict(window_ms=5., nominal_ms=.4, transfer_ms=.4,
        publication_ms=.1, graph_end=end, host_start=1.)
    with patch('nanovllm.expert.prefetcher.adaptive_budget.perf_counter', return_value=1.003):
        assert rt.adaptive_verify_can_admit(4, 1.6, .4)  # max(3, 1.6) + .4 + .5 = 3.9
    with patch('nanovllm.expert.prefetcher.adaptive_budget.perf_counter', return_value=1.005):
        assert not rt.adaptive_verify_can_admit(4, 1.6, .4)
    end.query.return_value = True
    assert not rt.adaptive_verify_can_admit(0, 0., .4)
    end.synchronize.assert_not_called()


def test_feedback_waits_for_both_device_events_without_host_synchronization():
    rt = calibrated()
    boundary, start, end, graph_end = [MagicMock() for _ in range(4)]
    end.query.return_value = False
    graph_end.query.return_value = True
    boundary.elapsed_time.side_effect = lambda ev: 5 if ev is graph_end else 1
    start.elapsed_time.return_value = 2
    batch = dict(key=('verify', 5, 0), boundary=boundary, transfer_start=start,
                 transfer_end=end, graph_end=graph_end, submitted=5, capacity=5, warmup=False)
    rt._adaptive_verify_pending = [batch]
    rt.poll_adaptive_verify_feedback()
    assert rt._adaptive_verify_pending == [batch]
    assert rt._profile['predictive_adaptive_verify_feedback_count'] == 0
    end.query.return_value = True
    rt.poll_adaptive_verify_feedback()
    assert rt._adaptive_verify_pending == []
    assert rt._profile['predictive_adaptive_verify_feedback_count'] == 1
    for event in (boundary, start, end, graph_end):
        event.synchronize.assert_not_called()


def test_zero_window_does_not_use_the_legacy_unlimited_budget_sentinel():
    rt = calibrated()
    rt._verify_budget_state(('verify', 5, 0)).launch_ms = 10
    assert rt.adaptive_verify_budget_ms(('verify', 5, 0), 2, .8) == 1e-9


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA feedback event ordering')
def test_real_device_feedback_detects_transfer_stream_overrun():
    rt = calibrated()
    rt.config.predictive_segment_fence = True
    rt.config.predictive_adaptive_verify_budget = True
    rt.record_segment_compute_ms('verify', 0, 3., bucket=5)
    torch.cuda.synchronize()
    rt.prepare_segment_prefetch('verify', 0, 5)
    torch.cuda._sleep(2_000_000)
    end = torch.cuda.Event(enable_timing=True)
    end.record()
    rt.mark_adaptive_verify_graph_end(end)
    rt.segment_transfer_budget_ms('verify', 12.)
    rt.mark_adaptive_verify_transfer_start()
    with torch.cuda.stream(rt.transfer_stream):
        torch.cuda._sleep(30_000_000)
    rt.finish_adaptive_verify_batch(1)
    torch.cuda.synchronize()
    rt.poll_adaptive_verify_feedback()
    state = rt._verify_budget_state(('verify', 5, 0))
    assert state.dma_late_count == 1
    assert state.multiplier == .8
    assert not rt._adaptive_verify_pending
