from unittest.mock import MagicMock

import pytest

from nanovllm.utils import verify_op_events as events


def test_no_capture_context_skips_environment_and_cuda(monkeypatch):
    monkeypatch.setattr(events, '_capture_stack', [])
    enabled = MagicMock(side_effect=AssertionError('inactive hook read flags'))
    cuda = MagicMock(side_effect=AssertionError('inactive hook queried CUDA'))
    monkeypatch.setattr(events, 'verify_op_event_enabled', enabled)
    monkeypatch.setattr(events.torch.cuda, 'is_available', cuda)
    with events.verify_op_event('moe.plan', 3):
        pass
    enabled.assert_not_called()
    cuda.assert_not_called()


def test_active_capture_records_event_even_on_exception(monkeypatch):
    monkeypatch.setattr(events, '_capture_stack', [('verify', 5, 2)])
    monkeypatch.setattr(events, '_events_by_graph', {})
    monkeypatch.setattr(events, 'verify_op_event_enabled', lambda: True)
    monkeypatch.setattr(events, 'latency_breakdown_event_enabled', lambda: False)
    monkeypatch.setattr(events.torch.cuda, 'is_available', lambda: True)
    begin, end = MagicMock(), MagicMock()
    monkeypatch.setattr(events.torch.cuda, 'Event', MagicMock(side_effect=[begin, end]))
    monkeypatch.setattr(events.torch.cuda, 'current_stream', lambda: 'test-stream')
    with pytest.raises(ValueError):
        with events.verify_op_event('moe.plan', 3):
            raise ValueError('test')
    begin.record.assert_called_once_with('test-stream')
    end.record.assert_called_once_with('test-stream')
    saved = events._events_by_graph[('verify', 5, 2)]
    assert len(saved) == 1 and saved[0].layer_idx == 3 and saved[0].label == 'moe.plan'


def test_latency_only_filter_is_preserved(monkeypatch):
    monkeypatch.setattr(events, '_capture_stack', [('verify', 5, 2)])
    monkeypatch.setattr(events, 'verify_op_event_enabled', lambda: True)
    monkeypatch.setattr(events, 'latency_breakdown_event_enabled', lambda: True)
    monkeypatch.setattr(events.torch.cuda, 'is_available', lambda: True)
    monkeypatch.delenv('NANOVLLM_VERIFY_OP_EVENT_TIMING', raising=False)
    create = MagicMock(side_effect=AssertionError('filtered label created events'))
    monkeypatch.setattr(events.torch.cuda, 'Event', create)
    with events.verify_op_event('moe.plan', 3):
        pass
    create.assert_not_called()
