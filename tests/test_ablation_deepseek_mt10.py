"""Protocol, narrow eager adapter, and complete synthetic report regression."""
from collections import Counter
import dataclasses
from pathlib import Path
import subprocess
from types import SimpleNamespace

import pytest
import torch

from experiments.ablation_deepseek_mt10_20260924 import common as c
from experiments.ablation_deepseek_mt10_20260924 import report, runtime


def test_exact_matrix_and_adjacent_changes():
    assert len(c.RUNGS) == 8 and c.INDICES == tuple(range(0, 40, 4))
    configs = [dataclasses.asdict(c.resolve(r)) for r in c.RUNGS]
    for i, cfg in enumerate(configs):
        assert cfg["enforce_eager"] == (i < 3)
        assert cfg["enable_speculative"] == (i >= 2)
        assert cfg["heterogeneous_gpu_cache_enabled"] == (i > 0)
        assert cfg["spec_enable_prefetch"] == (i >= 5)
        assert cfg["acceptance_predictor_enabled"] == (i == 7)
        assert cfg["draft_reroute_policy"] == ("round_robin" if i == 0 else "drop_miss" if i < 4 else "round_robin")
        assert cfg["verify_cuda_graph_bucket_steps"] == list(range(2, 8))
        assert cfg["draft_top_c"] == 0 and cfg["kt_numa_nodes"] == [0]
        assert not cfg["engine_profile"] and not cfg["spec_profile"]
        assert sum(c.expected_slots(c.RUNGS[i]).values()) == (1092 if i else 0)
    def changed(a, b):
        return {k for k in a if a[k] != b[k]} - {"dist_port"}
    assert changed(configs[1], configs[2]) == {"inference_mode", "enable_speculative"}
    assert changed(configs[2], configs[3]) == {
        "enforce_eager", "draft_cuda_graph_enabled", "verify_cuda_graph", "verify_cuda_graph_kt_hybrid"}
    assert changed(configs[3], configs[4]) == {"draft_reroute_policy"}
    assert changed(configs[5], configs[6]) == {"heterogeneous_slot_allocation", "heterogeneous_slot_profile_csv"}
    assert changed(configs[6], configs[7]) == {"max_draft_tokens", "acceptance_predictor_enabled",
        "draft_stop_policy", "draft_tpot_stop_rule", "draft_tpot_model_free_route_cost_mode"}
    assert len(set(c.expected_slots(c.RUNGS[6]).values())) > 1


@pytest.mark.parametrize("mode,prefill,n,expected", [
    ("normal", False, 1, True), ("normal", True, 1, False),
    ("normal", True, 128, False), ("verify", True, 5, True),
    ("verify", True, 32, False), ("draft", False, 1, False),
])
def test_matched_dispatch_scope(mode, prefill, n, expected):
    assert runtime.should_use_matched_target(mode, prefill, n) is expected


def test_adapter_restores_and_draft_keeps_original(monkeypatch):
    from nanovllm.models.deepseek_v2 import DeepseekV2ForCausalLM as Model
    from nanovllm.utils.context import set_context, reset_context
    def original(*args):
        return "original"
    monkeypatch.setattr(Model, "forward", original)
    block = SimpleNamespace(execution_mode="verify", cpu_backend=object())
    fake = SimpleNamespace(model=SimpleNamespace(layers=[SimpleNamespace(mlp=SimpleNamespace()), SimpleNamespace(mlp=block)]),
                           forward_graph_kt_hybrid=lambda *args: "hybrid")
    counts = Counter()
    try:
        set_context(True)
        with runtime.matched_static_eager(True, counts):
            assert Model.forward(fake, torch.zeros(5), None) == "hybrid"
            block.execution_mode = "draft"
            assert Model.forward(fake, torch.zeros(1), None) == "original"
        assert Model.forward is original and counts == {"matched_verify_eager": 1}
    finally:
        reset_context()


def test_diagnostic_override_is_scoped():
    from nanovllm.models.qwen3_moe import Qwen3MoeHeterogeneousSparseMoeBlock as Block
    assert not hasattr(Block, "_skip_expert_set_profile")
    with runtime.suppress_inactive_route_diagnostic():
        assert Block._skip_expert_set_profile
    assert not hasattr(Block, "_skip_expert_set_profile")


def test_control_check_uses_inference_mode_and_restores(monkeypatch):
    random = torch.randn
    monkeypatch.setattr(torch, "randn", lambda *args, **kwargs: random(
        *args, **{**kwargs, "device": "cpu"}))
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)

    class Block:
        execution_mode = "verify"
        cpu_backend = SimpleNamespace(hidden_size=4)

        def __init__(self):
            with torch.inference_mode():
                self.buffer = torch.empty(1)

        def __call__(self, hidden):
            assert torch.is_inference_mode_enabled()
            assert self.execution_mode == "normal"
            self.buffer.zero_()
            return hidden

        forward_verify_kt_hybrid = __call__

        def consume_profile(self):
            self.consumed = True

    block = Block()
    runner = SimpleNamespace(model=SimpleNamespace(model=SimpleNamespace(
        layers=[SimpleNamespace(mlp=SimpleNamespace()), SimpleNamespace(mlp=block)])))
    result = runtime.control_check(runner)
    assert result["passed"] and len(result["checks"]) == 2
    assert block.execution_mode == "verify" and block.consumed
    assert not torch.is_inference_mode_enabled()


def synthetic_suite(root):
    plan = dict(configs={}, slots={}, prompts=[dict(id=str(81+j), source_index=j, tokens=[1, 2], text=f"prompt {j}")
                                             for j in c.INDICES], source_hashes=c.source_hashes(), model_files={})
    for i, rung in enumerate(c.RUNGS):
        folder = root / "smoke" / rung
        cfg = dataclasses.asdict(c.resolve(rung))
        cfg.pop("hf_config")
        cfg["num_kvcache_blocks"] = 25
        plan["configs"][rung] = cfg
        slots = c.expected_slots(rung)
        plan["slots"][rung] = slots
        placement = {layer: dict(count=n, experts=list(range(n))) for layer, n in slots.items()}
        c.save(folder / "initial_slots.json", placement)
        c.save(folder / "measured_start_slots.json", placement)
        c.save(folder / "resolved_config.json", cfg)
        c.save(folder / "operator_check.json", dict(passed=True))
        c.save(folder / "status.json", dict(state="complete"))
        paths = ({"matched_decode_eager": 5110} if i < 2 else
                 {"matched_verify_eager": 1030} if i == 2 else
                 {"_replay_draft_graph": 1, "_run_verify_with_kt_hybrid_graph": 1})
        c.save(folder / "warmup_paths.json", paths)
        traces = [dict(sequences=[dict(drafted_tokens=min(4, n-1), accepted_draft_tokens=min(4, n-1),
                                      remaining_before=n)]) for n in range(511, 0, -5)] if i >= 2 else []
        rows = []
        for n, prompt in enumerate(plan["prompts"]):
            row = dict(sample_id=prompt["id"], source_index=prompt["source_index"], prompt_tokens=2,
                generated_token_ids=[1, 2]*256, generated_output_tokens=512, generated_text="synthetic text",
                decode_sec=5.11, decode_token_intervals=511, output_validation_error="", tpot_ms=10.0,
                max_repeated_token_run=1, **c.trace_counts(traces, rung))
            rows.append(row)
            c.save(folder / f"request_{n:03d}.json", row)
            c.save(folder / f"trace_{n:03d}.json", traces)
        c.save(folder / "summary.json", dict(**c.summarize(rows), complete=True, paths=paths,
            memory=dict(slots=slots, active_expert_slots=sum(slots.values()), routed_gpu_weight_bytes=100 if i else 0,
                        cuda_max_allocated=1234, shared_expert_parameter_bytes=234), weight_check=dict(no_routed_gpu_weights=not i, all_samples_equal=True),
            prefetch=dict(prefetch_submit_count=1) if i >= 5 else {}))
    c.save(root / "plan.json", plan)


def test_full_audit_and_single_plot(tmp_path):
    synthetic_suite(tmp_path)
    _, rows, quality, outputs, _ = report.audit(tmp_path)
    assert len(rows) == len(quality) == 8 and len(outputs) == 80
    subprocess.run([c.PLOT_PYTHON, str(c.HERE / "report.py"), "--output", str(tmp_path)], check=True)
    for name in ("report.md", "summary.csv", "ablation.png", "ablation.pdf", "ablation.svg"):
        assert (tmp_path / name).stat().st_size > 0
    assert not c.read(tmp_path / "audit.json")["quality_judged"]
    path = tmp_path / "smoke" / c.RUNGS[3] / "summary.json"
    row = c.read(path)
    row["paths"] = {"_replay_draft_graph": 1}
    c.save(path, row)
    with pytest.raises(AssertionError):
        report.audit(tmp_path)


def test_incomplete_and_mismatched_protocol_fail(tmp_path):
    synthetic_suite(tmp_path)
    path = tmp_path / "smoke" / c.RUNGS[1] / "resolved_config.json"
    cfg = c.read(path)
    cfg["kt_num_threads"] = 8
    c.save(path, cfg)
    with pytest.raises(AssertionError):
        report.audit(tmp_path)


def test_native_dynamic_k_and_dense_layer_exclusion():
    cfg = c.resolve(c.RUNGS[7])
    assert cfg.max_draft_tokens == 6
    assert cfg.draft_tpot_min_steps == 3
    assert cfg.acceptance_model_free_source == "online_guarded"
    for rung in c.RUNGS:
        assert set(c.expected_slots(rung)) == {str(n) for n in range(1, 27)}
        assert c.resolve(rung).draft_reroute_artifact == ""


def test_adapter_restores_inherited_forward():
    from nanovllm.models.deepseek_v2 import DeepseekV2ForCausalLM as Model
    assert "forward" not in Model.__dict__
    inherited = Model.forward
    with runtime.matched_static_eager(True, Counter()):
        assert "forward" in Model.__dict__
    assert "forward" not in Model.__dict__ and Model.forward is inherited
    with runtime.matched_static_eager(False, Counter()):
        assert "forward" not in Model.__dict__
    assert "forward" not in Model.__dict__


def test_shared_experts_cannot_disappear(tmp_path):
    synthetic_suite(tmp_path)
    path = tmp_path / "smoke" / c.RUNGS[0] / "summary.json"
    row = c.read(path)
    row["memory"]["shared_expert_parameter_bytes"] = 0
    c.save(path, row)
    with pytest.raises(AssertionError):
        report.audit(tmp_path)


def test_deepseek_prompt_keeps_native_bos():
    from transformers import AutoTokenizer
    from nanovllm.engine.llm_engine import encode_prompt_for_model
    tokenizer = AutoTokenizer.from_pretrained(str(c.MODEL), use_fast=True)
    cfg = c.resolve(c.RUNGS[0])
    tokens = encode_prompt_for_model(tokenizer, "Explain a database index.", cfg.hf_config)
    assert tokens[0] == tokenizer.bos_token_id
