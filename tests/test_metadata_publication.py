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
