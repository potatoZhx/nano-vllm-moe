from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import RUNGS, MODELS, QWEN_PROFILE, allocation, expected_slots, overrides, resolve
from calibrate import normalize, profile_rows


def test_ladder_boundaries_and_native_reroute(tmp_path):
    for model in MODELS:
        for i, rung in enumerate(RUNGS):
            cfg = resolve(model, rung, tmp_path)
            assert cfg.heterogeneous_gpu_cache_enabled == (i >= 2)
            assert cfg.heterogeneous_slot_allocation == ("profile_weighted" if i >= 4 else "uniform")
            assert cfg.spec_enable_prefetch == (i >= 4)
            assert cfg.cost_auto_calibrate == (i >= 4)
            assert cfg.enforce_eager == (i == 0)
            assert cfg.inference_mode == ("heter" if i < 2 else "spec")
            assert cfg.max_draft_tokens == (4 if i < 5 else 9 if model == "qwen" else 6)
            assert cfg.draft_stop_policy == ("none" if i < 5 else "tpot")
            if i in (2, 3):
                assert set(expected_slots(model, rung, tmp_path).values()) == {42}
            if i < 2:
                assert set(expected_slots(model, rung, tmp_path).values()) == {0}
            if i >= 3:
                assert cfg.draft_reroute_policy == ("entropy_cache_bias" if model == "qwen" else "round_robin")


def test_qwen_existing_profile_exact_budget():
    slots = allocation("qwen", QWEN_PROFILE)
    assert len(slots) == 48 and sum(slots.values()) == 2016
    assert len(set(slots.values())) > 1


def test_decode_profile_windows_do_not_cross_requests(tmp_path):
    request1 = {str(i): [[0, 1, 2, 3, 4, 5]] * 127 for i in range(1, 27)}
    request2 = {str(i): [[6, 7, 8, 9, 10, 11]] * 127 for i in range(1, 27)}
    rows = profile_rows([request1, request2])
    assert len(rows) == 26 * 8
    assert all(r["unique_expert_count_mean"] == 6 for r in rows)
    assert all(r["physical_layer_idx"] == r["layer_idx"]+1 for r in rows)
    assert all(r["window_count"] == 2 * (128-r["segment_size"]) for r in rows)
    with pytest.raises(AssertionError):
        profile_rows([{**request1, "0": request1["1"]}])


def test_profile_rejects_missing_layer_and_uniform(tmp_path):
    path = tmp_path / "profile.csv"
    path.write_text("layer_idx,unique_expert_count_mean\n0,20\n")
    with pytest.raises(AssertionError, match="mapping"):
        allocation("deepseek", path)
    path.write_text("layer_idx,unique_expert_count_mean\n" + "".join(f"{i},20\n" for i in range(26)))
    with pytest.raises(AssertionError, match="nonuniform"):
        allocation("deepseek", path)
    path.write_text("layer_idx,unique_expert_count_mean\n" + "".join(f"{i},{15+i}\n" for i in range(26)))
    slots = allocation("deepseek", path)
    assert set(map(int, slots)) == set(range(1, 27)) and sum(slots.values()) == 1092


def test_overlap_normalization():
    assert normalize(" Ｈello\n WORLD ") == "hello world"
