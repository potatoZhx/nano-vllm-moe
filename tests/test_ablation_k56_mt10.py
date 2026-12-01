"""K=5/6 isolation, actual trace shapes, unchanged model semantics, and reports."""
import dataclasses
import subprocess
from types import SimpleNamespace

import pytest
import torch

from experiments.ablation_k56_mt10_20260924 import protocol as p, report, batch
from experiments.ablation_k56_mt10_20260924.run import make_runner


@pytest.mark.parametrize("model", p.MODELS)
@pytest.mark.parametrize("fixed_k", p.FIXED_KS)
def test_only_fixed_k_changes_and_native_dynamic_preserved(model, fixed_k):
    c, runtime = p.build(model, fixed_k)
    original = p.load_module("original_protocol", p.base_directory(model) / "common.py")
    for i, rung in enumerate(p.RUNGS):
        old = dataclasses.asdict(original.resolve(rung))
        new = dataclasses.asdict(c.resolve(rung))
        changed = {k for k in old if old[k] != new[k]}
        assert changed == ({"max_draft_tokens"} if 2 <= i <= 6 else set())
        assert fixed_k+1 in new["verify_cuda_graph_bucket_steps"]
        assert fixed_k+1 in new["kt_capture_bs"]
        assert runtime.should_use_matched_target("verify", True, fixed_k+1)
        assert c.expected_slots(rung) == original.expected_slots(rung)
    assert c.resolve(p.RUNGS[7]).max_draft_tokens == (6 if model == "deepseek" else 9)
    assert original.resolve(p.RUNGS[2]).max_draft_tokens == 4
    other, _ = p.build(model, 6 if fixed_k == 5 else 5)
    assert c.resolve(p.RUNGS[2]).max_draft_tokens == fixed_k
    assert other.resolve(p.RUNGS[2]).max_draft_tokens != fixed_k


@pytest.mark.parametrize("fixed_k", p.FIXED_KS)
def test_trace_rejects_wrong_k_and_permits_tail(fixed_k):
    c, _ = p.build("deepseek", fixed_k)
    traces = [dict(sequences=[dict(drafted_tokens=min(fixed_k, n-1),
        accepted_draft_tokens=min(fixed_k, n-1), remaining_before=n)])
        for n in range(511, 0, -(fixed_k+1))]
    for rung in p.RUNGS[2:]:
        assert c.trace_counts(traces, rung)["rounds"] == len(traces)
    traces[0]["sequences"][0]["drafted_tokens"] = 4
    traces[0]["sequences"][0]["accepted_draft_tokens"] = 4
    with pytest.raises(AssertionError):
        c.trace_counts(traces, p.RUNGS[2])


@pytest.mark.parametrize("fixed_k", p.FIXED_KS)
def test_control_check_covers_k_plus_one_with_dense_first(monkeypatch, fixed_k):
    random = torch.randn
    monkeypatch.setattr(torch, "randn", lambda *a, **kw: random(*a, **{**kw, "device": "cpu"}))
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    class Block:
        execution_mode = "verify"
        cpu_backend = SimpleNamespace(hidden_size=4)
        def __call__(self, hidden):
            assert torch.is_inference_mode_enabled() and self.execution_mode == "normal"
            return hidden
        forward_verify_kt_hybrid = __call__
        def consume_profile(self):
            self.consumed = True
    block = Block()
    runner = SimpleNamespace(model=SimpleNamespace(model=SimpleNamespace(
        layers=[SimpleNamespace(mlp=object()), SimpleNamespace(mlp=block)])))
    result = p.control_check(runner, verify_tokens=fixed_k+1)
    assert [x["tokens"] for x in result["checks"]] == [1, fixed_k+1]
    assert block.execution_mode == "verify" and block.consumed


def synthetic_suite(root, model, fixed_k):
    c, _ = p.build(model, fixed_k)
    plan = dict(model_key=model, fixed_k=fixed_k, dynamic_k_range=[c.DYNAMIC_MIN, c.DYNAMIC_MAX], configs={}, slots={}, prompts=[dict(id=str(81+j), source_index=j, tokens=[1, 2], text=f"prompt {j}")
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
        c.save(folder / "operator_check.json", dict(passed=True, checks=[dict(tokens=1), dict(tokens=fixed_k+1)]))
        c.save(folder / "status.json", dict(state="complete"))
        paths = ({"matched_decode_eager": 5110} if i < 2 else
                 {"matched_verify_eager": 1030} if i == 2 else
                 {"_replay_draft_graph": 1, "_run_verify_with_kt_hybrid_graph": 1})
        c.save(folder / "warmup_paths.json", paths)
        traces = [dict(sequences=[dict(drafted_tokens=min(fixed_k, n-1), accepted_draft_tokens=min(fixed_k, n-1),
                                      remaining_before=n)]) for n in range(511, 0, -(fixed_k+1))] if i >= 2 else []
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


@pytest.mark.parametrize("model", p.MODELS)
@pytest.mark.parametrize("fixed_k", p.FIXED_KS)
def test_synthetic_complete_report_and_wrong_shape_rejected(tmp_path, model, fixed_k):
    synthetic_suite(tmp_path, model, fixed_k)
    c, (_, rows, quality, outputs, _) = report.audit(tmp_path)
    assert len(rows) == len(quality) == 8 and len(outputs) == 80
    subprocess.run([c.PLOT_PYTHON, str(p.HERE / "report.py"), "--output", str(tmp_path)], check=True)
    for name in ("report.md", "summary.csv", "ablation.png", "ablation.pdf", "ablation.svg"):
        assert (tmp_path / name).stat().st_size > 0
    assert c.read(tmp_path / "audit.json")["fixed_k"] == fixed_k
    row = c.read(tmp_path / "smoke" / p.RUNGS[2] / "operator_check.json")
    row["checks"][-1]["tokens"] = 5
    c.save(tmp_path / "smoke" / p.RUNGS[2] / "operator_check.json", row)
    with pytest.raises(AssertionError):
        report.audit(tmp_path)


def test_all_four_plans_freeze_correct_k_and_same_prompts(tmp_path):
    batch.prepare(tmp_path)
    configurations = {}
    for job in batch.jobs():
        runner = make_runner(job["model"], job["fixed_k"])
        plan = runner.prepare(tmp_path / job["name"])
        assert plan["fixed_k"] == job["fixed_k"]
        assert plan["model_key"] == job["model"]
        assert len(plan["prompts"]) == 10
        assert plan["monitor_seconds"] == 1800
        runner.c.verify_frozen(plan)
        configurations[job["name"]] = plan
    for model in p.MODELS:
        assert configurations[f"{model}_k5"]["prompts"] == configurations[f"{model}_k6"]["prompts"]
    with pytest.raises(AssertionError):
        make_runner("deepseek", 6).prepare(tmp_path / "deepseek_k5")


def test_batch_aggregate_has_all_320_requests(tmp_path):
    for job in batch.jobs():
        folder = tmp_path / job["name"]
        synthetic_suite(folder, job["model"], job["fixed_k"])
        c, _ = p.build(job["model"], job["fixed_k"])
        c.save(folder / "status.json", dict(state="complete"))
        _, (_, _, _, _, hashes) = report.audit(folder)
        c.save(folder / "audit.json", dict(raw_hashes=hashes))
    c.save(tmp_path / "batch_plan.json", dict(jobs=batch.jobs()))
    report.write_batch_report(tmp_path)
    assert len(c.read(tmp_path / "summary.json")) == 32
    assert c.read(tmp_path / "audit.json")["requests"] == 320
    assert "deepseek_k5" in (tmp_path / "report.md").read_text()
    assert "qwen_k6" in (tmp_path / "report.md").read_text()
