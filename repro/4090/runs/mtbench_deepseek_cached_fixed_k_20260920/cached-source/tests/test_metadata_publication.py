from dataclasses import fields
from types import SimpleNamespace

import pytest
import torch
from unittest.mock import MagicMock

from nanovllm.expert.runtime_meta import (
    LayerRuntimeMetaCPU, ModelRuntimeMetaRecorder, RuntimeMetaOffloadHandle,
)


def assert_metadata_equal(left, right):
    assert left.keys() == right.keys()
    for layer in left:
        for field in fields(LayerRuntimeMetaCPU):
            a, b = getattr(left[layer], field.name), getattr(right[layer], field.name)
            if isinstance(a, torch.Tensor):
                assert a.dtype == b.dtype
                assert b.device.type == "cpu"
                assert torch.equal(a, b), (layer, field.name)
            else:
                assert a == b, (layer, field.name)


@pytest.mark.parametrize("hybrid", [False, True])
@pytest.mark.parametrize("scores", [False, True])
@pytest.mark.parametrize("bounds", [(0, 5), (1, 4), (3, 3)])
def test_numpy_histogram_matches_torch_and_survives_host_slot_reuse(hybrid, scores, bounds):
    config = SimpleNamespace(prefetch_metadata_cpu_backend="torch")
    recorder = ModelRuntimeMetaRecorder(config, SimpleNamespace(
        num_hidden_layers=5, num_experts_per_tok=2, num_experts=4))
    host = {
        "token_count": torch.tensor([3, 9, 2, 0, 1], dtype=torch.int32),
        "activation_count": torch.tensor([[1, 0, 2, 0], [0, 3, 0, 1],
                                           [0, 0, 0, 0], [1, 0, 0, 1],
                                           [0, 1, 0, 1]], dtype=torch.int32),
    }
    if scores:
        host["score_sum"] = host["activation_count"].float() * 0.375
    if hybrid:
        host["expert_status"] = torch.tensor([[2, 2, 1, 0]] * 5, dtype=torch.int32)
        host["execution_activation_count"] = host["activation_count"] + 2
    recorder.host_buffer_pools[("verify_kt_hybrid", 10)] = [host]

    class Event:
        ready = False

        def query(self):
            return self.ready

        def synchronize(self):
            self.ready = True

    handle = RuntimeMetaOffloadHandle(
        step_id=21, mode="verify_kt_hybrid", event=Event(), token_capacity=10,
        logical_token_count=3, execution_token_count=10, buffer_bytes=100,
        layer_start_idx=bounds[0], layer_end_idx=bounds[1],
        metadata_format="histogram_kt_hybrid" if hybrid else "histogram",
    )
    assert recorder.collect(handle) is None
    reference = recorder.collect(handle, wait=True)
    config.prefetch_metadata_cpu_backend = "numpy"
    result = recorder.collect(handle)
    assert_metadata_equal(reference, result)
    for tensor in host.values():
        tensor.fill_(0)
    assert_metadata_equal(reference, result)


@pytest.mark.parametrize("early", [False, True])
@pytest.mark.parametrize("skip", [False, True])
@pytest.mark.parametrize("profile", [False, True])
def test_history_publication_precedes_profile_work_without_extra_transfers(early, skip, profile):
    from nanovllm.engine.model_runner import ModelRunner
    from nanovllm.expert.runtime_meta import _ImmediateEvent

    runner = object.__new__(ModelRunner)
    runner.config = SimpleNamespace(predictive_verify_history_early_publish=early)
    runner._skip_metadata_observe = skip
    runner.profile_enabled = profile
    runner.runtime_meta_recorder = MagicMock()
    runner.runtime_meta_recorder.collect.return_value = {0: "owned metadata"}
    runner.prefetch_runtime = MagicMock()
    runner.prefetch_runtime.observe_verify.return_value = {}
    calls = []
    runner.prefetch_runtime.publish_verify_history.side_effect = lambda *a, **kw: calls.append("publish")
    runner.prefetch_runtime.observe_verify.side_effect = lambda *a, **kw: calls.append("observe") or {}
    runner._record_verify_metadata_profile_from_runtime_meta = lambda *a, **kw: calls.append("profile")
    runner._observe_perfect_match_metadata = lambda **kw: None
    handle = SimpleNamespace(event=_ImmediateEvent(), buffer_bytes=32)
    item = dict(handle=handle, mode="verify_kt_hybrid", step_id=5,
                record_verify_consumed=False, submit_after_phase=None, enqueue_ms=0,
                enqueue_ts_ms=0)
    assert runner._process_prefetch_metadata_item(item, block=False, processing_origin="worker")
    expected = (["publish"] if early and not skip else []) + ["profile"]
    if not skip:
        expected += ["observe"]
    assert calls == expected
    runner.prefetch_runtime._begin_prefetch_transfer.assert_not_called()
    if profile:
        publish_ms = runner._profile["run_verify_kt_hybrid_metadata_history_publish_ms"]
        assert (publish_ms > 0) == (early and not skip)
        assert runner._profile["run_verify_kt_hybrid_metadata_observe_ms"] >= publish_ms


@pytest.mark.parametrize("early", [False, True])
@pytest.mark.parametrize("mode", ["draft", "verify", "verify_kt_hybrid"])
def test_early_candidates_available_before_accounting_and_previous_call_is_consumed(early, mode):
    from nanovllm.engine.model_runner import ModelRunner
    from test_predictive_cyclic_prefetch import runtime, candidates
    from test_predictive_prefetch import _meta
    from nanovllm.expert.runtime_meta import _ImmediateEvent

    rt = runtime()
    rt.config.predictive_metadata_early_publish = early
    rt.begin_draft_iteration(10)
    metadata = _meta(1, [2], 10, mode=mode)
    runner = object.__new__(ModelRunner)
    runner.config = rt.config
    runner.profile_enabled = False
    runner.runtime_meta_recorder = MagicMock()
    runner.runtime_meta_recorder.collect.return_value = metadata
    runner.prefetch_runtime = rt
    runner._observe_perfect_match_metadata = lambda **kw: None
    observed = []
    runner._record_verify_metadata_profile_from_runtime_meta = lambda *a, **kw: observed.append(
        [c.expert_idx for c in candidates(rt, step=10)])
    item = dict(handle=SimpleNamespace(event=_ImmediateEvent(), buffer_bytes=32),
                mode=mode, step_id=10, record_verify_consumed=False,
                submit_after_phase=None, enqueue_ms=0, enqueue_ts_ms=0)
    assert runner._process_prefetch_metadata_item(item, block=False, processing_origin="worker")
    assert observed == ([[2]] if early else [[]])
    assert [c.expert_idx for c in candidates(rt, step=10)] == [2]
    assert not rt.inflight
    if mode == "draft":
        assert rt._draft_m3_layers_by_step[10] == {1: False}
        rt.begin_draft_iteration(11)
        assert rt.submit_draft_segment_indexed_prefetch(step_id=11, phase="start", frontier_layer_idx=0) == 1
        assert rt._profile["predictive_cyclic_draft_submit_draft_previous_call_count"] == 1
        assert rt._profile["predictive_cyclic_draft_submit_draft_future_call_count"] == 0


def test_late_early_snapshot_cannot_restore_previous_round_or_duplicate_confidence():
    from test_predictive_cyclic_prefetch import runtime, candidates
    from test_predictive_prefetch import _meta
    rt = runtime()
    rt.begin_draft_iteration(10)
    metadata = _meta(1, [2], 10)
    published = rt.publish_draft_snapshot(metadata, 10)
    rt.observe_draft(metadata, 10, _published_runtime_meta=published)
    assert rt._profile["predictive_cyclic_observed_layer_count"] == 1
    rt.end_draft_iteration()
    rt.begin_draft_iteration(12)
    rt.observe_draft(metadata, 10, _published_runtime_meta=published)
    assert candidates(rt, step=12) == []
    assert rt._profile["predictive_cyclic_observed_layer_count"] == 1
