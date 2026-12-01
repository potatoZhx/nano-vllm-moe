"""Slots-first ordering, EOS-aware metrics, gated MT80, and complete reports."""
from collections import Counter
import subprocess

import pytest

from benchmarks.eval_tpot.data import load_mt_bench
from benchmarks.eval_tpot.metrics import finalize_prompt_result
from experiments.ablation_slots_first_k6_20260924 import protocol as p, report, batch


@pytest.mark.parametrize("model", p.MODELS)
@pytest.mark.parametrize("phase", p.PHASES)
def test_new_order_has_only_intended_adjacent_changes(model, phase):
    c, _ = p.build(model, phase)
    base, _ = p.legacy.build(model, 6)
    configs = [p.config_dict(c.resolve(r)) for r in p.RUNGS]
    for i, cfg in enumerate(configs):
        f = p.FEATURES[p.RUNGS[i]]
        assert cfg["spec_enable_prefetch"] == f["updater"]
        assert cfg["cost_auto_calibrate"] == f["updater"]
        assert cfg["enforce_eager"] != f["graph"]
        assert cfg["enable_speculative"] == f["draft"]
        assert cfg["heterogeneous_gpu_cache_enabled"] == f["cache"]
        assert cfg["heterogeneous_slot_allocation"] == ("profile_weighted" if f["profiled"] else "uniform")
        assert cfg["max_draft_tokens"] == (4 if i < 2 else 6 if i < 7 else c.DYNAMIC_MAX)
        assert sum(c.expected_slots(p.RUNGS[i]).values()) == ((1092 if model == "deepseek" else 2016) if i else 0)
        if i != 5:
            assert cfg == p.config_dict(base.resolve(base.RUNGS[i]))
    def diff(a, b):
        return {key for key in a if a[key] != b[key]} - {"dist_port"}
    assert diff(configs[4], configs[5]) == {"heterogeneous_slot_allocation", "heterogeneous_slot_profile_csv"}
    expected_updater = diff(p.config_dict(base.resolve(base.RUNGS[4])), p.config_dict(base.resolve(base.RUNGS[5])))
    assert diff(configs[5], configs[6]) == expected_updater
    assert c.expected_slots(p.RUNGS[5]) == c.expected_slots(p.RUNGS[6]) == c.expected_slots(p.RUNGS[7])
    assert c.IGNORE_EOS == (phase == "smoke")
    assert c.SAMPLES == (10 if phase == "smoke" else 80)


def result(n, *, ignore_eos=False, eos=99, terminate=True):
    tokens = [21, 22]*(n//2)+([21] if n % 2 else [])
    if terminate:
        tokens[-1] = eos
    decode = (n-1)*0.001
    return finalize_prompt_result(tokens, elapsed_sec=decode+0.01, prefill_sec=0.01,
        decode_sec=decode, prefill_steps=1, decode_steps=int(n > 1), prefill_step_ms=[10],
        decode_step_ms=[decode*1000] if n > 1 else [], output_sequence_count=1,
        max_tokens=512, ignore_eos=ignore_eos, eos_token_id=eos, prompt_tokens=[1, 2], max_model_len=4096)


@pytest.mark.parametrize("n", [1, 2, 7, 128, 512])
def test_eos_lengths_and_zero_decode_are_not_fixed_511(n):
    row = result(n)
    p.validate_result(row, ignore_eos=False, eos=99, normalize=True)
    p.validate_result(row, ignore_eos=False, eos=99)
    assert row["decode_token_intervals"] == n-1
    assert row["tpot_ms"] == (None if n == 1 else pytest.approx(1.0))


@pytest.mark.parametrize("bad", ["after_eos", "short_no_eos", "wrong_denominator", "zero_tpot"])
def test_invalid_outputs_are_not_silently_truncated_or_dropped(bad):
    row = result(1 if bad == "zero_tpot" else 7)
    p.validate_result(row, ignore_eos=False, eos=99, normalize=True)
    if bad == "after_eos":
        row["generated_token_ids"][2] = 99
    elif bad == "short_no_eos":
        row["generated_token_ids"][-1] = 22
        row["stopped_by"] = "finished"
    elif bad == "wrong_denominator":
        row["decode_token_intervals"] = 511
    else:
        row["tpot_ms"] = 0.0
    with pytest.raises(AssertionError):
        p.validate_result(row, ignore_eos=False, eos=99)


def traces_for(row, rung):
    if not p.FEATURES[rung]["draft"]:
        return []
    n, before, traces = row["generated_output_tokens"], 1, []
    while before < n:
        k = min(6, 512-before-1)
        emitted = min(k+1, n-before)
        bonus = int(emitted == k+1)
        committed = emitted-bonus
        after = before+emitted
        traces.append(dict(sequences=[dict(completion_before=before, max_tokens=512,
            remaining_before=512-before, drafted_tokens=k, accepted_draft_tokens=k,
            committed_draft_tokens=committed, emitted_bonus_tokens=bonus, emitted_tokens=emitted,
            next_token=row["generated_token_ids"][after-1] if bonus else 22,
            eos_terminated=after == n and row["stopped_by"] == "eos")]))
        before = after
    return traces


def test_terminal_round_without_bonus_has_correct_output_conservation():
    c, _ = p.build("deepseek", "mt80")
    row = result(4)
    p.validate_result(row, ignore_eos=False, eos=99, normalize=True)
    traces = traces_for(row, p.RUNGS[2])
    counts = p.trace_counts(traces, p.RUNGS[2], row, c)
    assert counts["drafted"] == counts["accepted_verified"] == 6
    assert counts["accepted"] == counts["emitted_decode_tokens"] == 3
    assert counts["bonus_tokens"] == 0
    assert counts["accepted"]+counts["rounds"]+1 != row["generated_output_tokens"]
    traces[0]["sequences"][0]["emitted_bonus_tokens"] = 1
    with pytest.raises(AssertionError):
        p.trace_counts(traces, p.RUNGS[2], row, c)


def test_no_decode_request_is_retained_but_excluded_from_quantiles():
    c, _ = p.build("qwen", "mt80")
    rows = [result(1), result(11)]
    for row in rows:
        p.validate_result(row, ignore_eos=False, eos=99, normalize=True)
        row.update(p.trace_counts([], p.RUNGS[0], row, c))
    summary = p.summarize(rows)
    assert summary["samples"] == 2 and summary["valid_tpot_requests"] == 1
    assert summary["zero_decode_requests"] == 1 and summary["output_tokens"] == 12
    assert summary["tpot_ms"] == summary["p50_ms"] == 1.0
    assert p.summarize(rows[:1])["tpot_ms"] is None
    p.assert_paths({}, p.RUNGS[3], decode_intervals=0)


def synthetic_suite(root, model, phase):
    c, _ = p.build(model, phase)
    samples = load_mt_bench(c.DATA)
    plan = dict(model_key=model, phase=phase, samples=c.SAMPLES, ignore_eos=c.IGNORE_EOS,
        fixed_k=6, features=p.FEATURES, dynamic_k_range=[c.DYNAMIC_MIN, c.DYNAMIC_MAX],
        source_indices=list(c.INDICES), eos_token_id=99, configs={}, slots={}, model_files={},
        source_hashes=c.source_hashes(), prompts=[dict(id=samples[j].sample_id, source_index=j,
            category=samples[j].metadata["category"], tokens=[1, 2], text=samples[j].text) for j in c.INDICES])
    for i, rung in enumerate(p.RUNGS):
        folder = root / "runs" / rung
        cfg = p.config_dict(c.resolve(rung))
        plan["configs"][rung] = dict(cfg)
        cfg.update(eos=99, num_kvcache_blocks=25)
        slots = c.expected_slots(rung)
        plan["slots"][rung] = slots
        placement = {layer: dict(count=n, experts=list(range(n))) for layer, n in slots.items()}
        c.save(folder / "initial_slots.json", placement)
        c.save(folder / "measured_start_slots.json", placement)
        c.save(folder / "resolved_config.json", cfg)
        c.save(folder / "operator_check.json", dict(passed=True, no_capture_or_replay=True,
            checks=[dict(tokens=1), dict(tokens=7)]))
        c.save(folder / "status.json", dict(state="complete", completed=c.SAMPLES))
        rows = []
        for j, prompt in enumerate(plan["prompts"]):
            n = 512 if phase == "smoke" else (1, 4, 15, 512)[j % 4]
            row = result(n, ignore_eos=c.IGNORE_EOS, terminate=n < 512)
            p.validate_result(row, ignore_eos=c.IGNORE_EOS, eos=99, normalize=True)
            traces = traces_for(row, rung)
            row.update(p.trace_counts(traces, rung, row, c), sample_id=prompt["id"],
                source_index=prompt["source_index"], category=prompt["category"], prompt_tokens=2,
                generated_text="synthetic text", sample_index=j)
            if j == 1:
                row["generated_text"] = "Synthetic repeat warning line.\n"*3
            rows.append(row)
            c.save(folder / f"request_{j:03d}.json", row)
            c.save(folder / f"trace_{j:03d}.json", traces)
        summary = p.summarize(rows)
        paths = (dict(matched_decode_eager=summary["decode_token_intervals"]) if i < 2 else
                 dict(matched_verify_eager=summary["rounds"], run_verify=summary["rounds"]) if i == 2 else
                 dict(_replay_draft_graph=summary["drafted"], _run_verify_with_kt_hybrid_graph=summary["rounds"]))
        c.save(folder / "warmup_paths.json", paths)
        c.save(folder / "summary.json", dict(**summary, complete=True, paths=paths,
            memory=dict(slots=slots, active_expert_slots=sum(slots.values()),
                routed_gpu_weight_bytes=100 if i else 0, shared_expert_parameter_bytes=234 if model == "deepseek" else 0,
                cuda_max_allocated=1234), weight_check=dict(no_routed_gpu_weights=not i, all_samples_equal=True),
            prefetch=dict(prefetch_submit_count=1) if p.FEATURES[rung]["updater"] else {},
            raw_request_hashes={f.name: c.sha(f) for pattern in ("request_*.json", "trace_*.json") for f in folder.glob(pattern)}))
    c.save(root / "plan.json", plan)
    c.save(root / "status.json", dict(state="complete"))
    return c


@pytest.mark.parametrize("model", p.MODELS)
@pytest.mark.parametrize("phase", p.PHASES)
def test_synthetic_complete_audit_and_static_profile_guard(tmp_path, model, phase):
    c = synthetic_suite(tmp_path, model, phase)
    report.write_report(tmp_path)
    _, _, rows, _, outputs, _ = report.verified_suite(tmp_path)
    assert len(rows) == 8 and len(outputs) == 8*c.SAMPLES
    if phase == "mt80":
        assert all(r["zero_decode_requests"] == 20 and r["eos_stops"] == 60 for r in rows)
    path = tmp_path / "runs" / p.RUNGS[5] / "measured_start_slots.json"
    slots = c.read(path)
    slots[next(iter(slots))]["experts"][0] = 999
    c.save(path, slots)
    with pytest.raises(AssertionError):
        report.audit(tmp_path)


def test_freeze_smoke_and_full_have_same_configs_and_different_eos(tmp_path):
    c = batch.prepare(tmp_path)
    for model in p.MODELS:
        smoke = c.read(tmp_path / "smoke" / model / "plan.json")
        full = c.read(tmp_path / "mt80" / model / "plan.json")
        assert smoke["configs"] == full["configs"] and smoke["source_hashes"] == full["source_hashes"]
        assert smoke["ignore_eos"] is True and full["ignore_eos"] is False
        assert smoke["source_indices"] == list(range(0, 40, 4))
        assert full["source_indices"] == list(range(80))
        assert len(Counter(x["category"] for x in full["prompts"])) == 8
    assert c.read(tmp_path / "batch_plan.json")["requests"] == 1440


def test_gate_requires_both_smokes_but_warnings_do_not_block(tmp_path):
    c = synthetic_suite(tmp_path / "smoke" / "deepseek", "deepseek", "smoke")
    report.write_report(tmp_path / "smoke" / "deepseek")
    with pytest.raises(FileNotFoundError):
        batch.smoke_gate(tmp_path)
    synthetic_suite(tmp_path / "smoke" / "qwen", "qwen", "smoke")
    report.write_report(tmp_path / "smoke" / "qwen")
    batch.smoke_gate(tmp_path)
    gate = c.read(tmp_path / "smoke_gate.json")
    assert gate["passed"] and not gate["quality_warnings_blocking"]
    assert any(gate["quality_warnings"]["deepseek"].values())
    for model in p.MODELS:
        synthetic_suite(tmp_path / "mt80" / model, model, "mt80")
        report.write_report(tmp_path / "mt80" / model)
    subprocess.run([c.PLOT_PYTHON, str(p.HERE / "report.py"), "--output", str(tmp_path), "--batch"], check=True)
    assert c.read(tmp_path / "audit.json")["requests"] == 1440
    assert c.read(tmp_path / "mt80" / "audit.json")["requests"] == 1280
    for phase in p.PHASES:
        for suffix in ("png", "pdf", "svg"):
            assert (tmp_path / phase / f"ablation.{suffix}").stat().st_size > 0
