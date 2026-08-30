from collections import defaultdict
from types import SimpleNamespace

import pytest
import torch

from nanovllm.config import build_config
from nanovllm.config.file_config import dump_effective_config
from nanovllm.engine.model_runner import ModelRunner
from nanovllm.utils.context import reset_context, set_context


QWEN = "/data1/models/Qwen3-30B-A3B"


def _spec_config(**overrides):
    values = {
        "inference_mode": "spec",
        "verify_cuda_graph": True,
        "max_draft_tokens": 4,
        "verify_cuda_graph_bucket_steps": [2],
    }
    values.update(overrides)
    return build_config(QWEN, config="generic", **values)


def test_auto_completion_adds_exact_k_plus_one_and_kt_buffer():
    config, resolution = _spec_config()
    assert config.verify_cuda_graph_bucket_steps == [2, 5]
    assert 5 in config.kt_capture_bs
    assert resolution.values["verify_cuda_graph_bucket_steps"] == [2, 5]
    assert resolution.sources["verify_cuda_graph_bucket_steps"].endswith(
        "+derived:max_draft_tokens"
    )
    assert "verify_cuda_graph_bucket_steps = [2, 5]" in dump_effective_config(
        resolution
    )


def test_explicit_bucket_override_can_disable_completion():
    config, resolution = _spec_config(
        verify_cuda_graph_auto_complete=False,
        verify_cuda_graph_bucket_steps=[2, 4],
    )
    assert config.verify_cuda_graph_bucket_steps == [2, 4]
    assert resolution.values["verify_cuda_graph_bucket_steps"] == [2, 4]
    assert resolution.sources["verify_cuda_graph_bucket_steps"] == "override"


def test_graph_disabled_path_only_normalizes_explicit_buckets():
    config, resolution = _spec_config(
        verify_cuda_graph=False,
        max_draft_tokens=8,
        verify_cuda_graph_bucket_steps=[4, 2, 4],
    )
    assert config.verify_cuda_graph_bucket_steps == [2, 4]
    assert resolution.values["verify_cuda_graph_bucket_steps"] == [2, 4]
    assert resolution.sources["verify_cuda_graph_bucket_steps"].endswith(
        "+derived:normalization"
    )


def test_dynamic_lengths_up_to_k_plus_one_all_use_a_completed_graph_bucket():
    config, _ = _spec_config(
        max_draft_tokens=8,
        verify_cuda_graph_bucket_steps=[2, 4],
    )
    runner = object.__new__(ModelRunner)
    runner.config = config
    runner.verify_graph_bs = config.verify_cuda_graph_bucket_steps
    runner.verify_prefix_graphs = {(2, 0): object()}
    runner.verify_graph_vars = {"block_tables": torch.zeros(1, 4, dtype=torch.int32)}

    try:
        for verify_length in range(1, 10):
            set_context(
                True,
                cu_seqlens_q=torch.tensor([0, verify_length], dtype=torch.int32),
            )
            assert ModelRunner._can_use_verify_cudagraph(runner, verify_length)
            assert ModelRunner._select_verify_bucket(runner, verify_length) >= verify_length
    finally:
        reset_context()


@pytest.mark.parametrize("buckets", [[], [0, 2], [-1], [True, 2], [2, 3.5]])
def test_invalid_verify_bucket_config_is_rejected(buckets):
    with pytest.raises((TypeError, ValueError), match="verify_cuda_graph_bucket_steps"):
        _spec_config(verify_cuda_graph_bucket_steps=buckets)


def test_profile_reports_effective_buckets_and_verify_graph_hits():
    runner = object.__new__(ModelRunner)
    runner.rank = 0
    runner.profile_enabled = True
    runner.config = SimpleNamespace(
        enable_speculative=True,
        max_draft_tokens=4,
        verify_cuda_graph_auto_complete=True,
        verify_cuda_graph_bucket_steps=[2, 5],
    )
    runner.verify_graph_bs = [2, 5]
    runner._profile = defaultdict(
        float,
        {
            "verify_graph_hit_count": 3,
            "verify_graph_fallback_count": 1,
        },
    )
    runner._ensure_prefetch_internal_state()

    profile = ModelRunner.get_profile(runner)
    assert profile["verify_cuda_graph_effective_buckets"] == [2, 5]
    assert profile["verify_cuda_graph_required_bucket"] == 5
    assert profile["verify_cuda_graph_auto_complete"] is True
    assert profile["verify_graph_hit_rate"] == pytest.approx(0.75)
