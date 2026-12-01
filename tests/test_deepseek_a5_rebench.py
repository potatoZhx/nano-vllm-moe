"""CPU-only protocol tests; GPU smoke runs before any formal request."""
import importlib.util
import copy
import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
SUITE = ROOT / "experiments/deepseek_a5_rebench"
spec = importlib.util.spec_from_file_location("rebench_common_test", SUITE / "common.py")
common = importlib.util.module_from_spec(spec)
spec.loader.exec_module(common)


@pytest.fixture
def runner(monkeypatch):
    monkeypatch.setitem(sys.modules, "common", common)
    spec = importlib.util.spec_from_file_location("rebench_runner_test", SUITE / "run.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_capacity_discovery_excludes_observation_lists(tmp_path, runner):
    common.save(tmp_path / "B24_r0.json", dict(status="ok", overhead_bytes=123))
    common.save(tmp_path / "B24_r0.observations.json", [dict(peak_bytes=999)])
    common.save(tmp_path / "B21_r1.json", dict(status="ok", overhead_bytes=456))
    common.save(tmp_path / "B21_r1.observations.json", [])
    common.save(tmp_path / "B21_r1.interrupted.json", dict(status="error"))
    common.save(tmp_path / "long_r0.json", dict(status="ok", overhead_bytes=789))
    assert sorted(r["overhead_bytes"] for r in runner.capacity_records(tmp_path)) == [123, 456]


@pytest.mark.parametrize("record", [[], {"status": "error", "overhead_bytes": 1},
    {"status": "ok"}, {"status": "ok", "overhead_bytes": -1},
    {"status": "ok", "overhead_bytes": float("nan")}])
def test_named_capacity_record_is_not_silently_ignored(tmp_path, runner, record):
    common.save(tmp_path / "B24_r0.json", record)
    with pytest.raises(AssertionError):
        runner.capacity_records(tmp_path)


def test_calibrate_next_budget_after_completed_observations(tmp_path, runner, monkeypatch):
    overhead = 6 * common.GIB
    common.save(tmp_path / "capacities/B24_r0.json", dict(status="ok", overhead_bytes=overhead))
    common.save(tmp_path / "capacities/B24_r0.observations.json", [dict(status="complete")])
    suite = object.__new__(runner.Suite)
    suite.output, suite.total_bytes = tmp_path, 24 * common.GIB
    suite.plan = dict(profile_path="unused", prompts={"mt_bench": [dict(tokens=[1]*i) for i in range(1,81)]})
    calls = []
    def run_job(job, destination):
        calls.append(job)
        return dict(ok=True, status="complete", peak_bytes=job["slots"]*common.EXPERT_BYTES+overhead,
                    folder=str(tmp_path/destination))
    suite.run_job = run_job
    monkeypatch.setattr(runner, "expected_slots", lambda profile, n: {str(i): n//26 for i in range(1,27)})
    capacity = suite.calibrate(21)
    expected = 26 * ((21*common.GIB-common.GUARD-overhead)//(26*common.EXPERT_BYTES))
    assert capacity["slots"] == expected
    assert [job["k"] for job in calls] == [8,0,1,2,3,4,6]
    assert all(job["request_indices"] == [0,79] for job in calls)
    assert suite.calibrate(21) == capacity
    assert len(calls) == 7
    assert len(runner.capacity_records(tmp_path / "capacities")) == 2


def test_resume_reuses_accepted_formal_group(runner):
    suite = object.__new__(runner.Suite)
    job = common.job_definition("three/mt_bench", "mt_bench", 80)
    result = dict(ok=True, job=job)
    suite.accepted = {job["label"]: result}
    suite.run_job = lambda *args: pytest.fail("Completed formal group was rerun")
    assert suite.formal(job) is result


@pytest.fixture
def resume_files(tmp_path, monkeypatch):
    monkeypatch.setattr(common, "HERE", tmp_path)
    source = tmp_path / "run.py"
    source.write_text("original runner\n")
    original = dict(source_hashes={str(source): common.sha(source)}, model_stats={},
                    base_config={"draft_reroute_policy": "drop_miss"}, prompts={"mt_bench": []})
    common.save(tmp_path / "plan.json", original)
    source.write_text("repaired runner\n")
    evidence = tmp_path / "evidence.txt"
    evidence.write_text("recorded original results\n")
    resumed = copy.deepcopy(original)
    resumed["source_hashes"][str(source)] = common.sha(source)
    resumed["resume_provenance"] = dict(scope="orchestration_only",
        original_plan_sha256=common.sha(tmp_path/"plan.json"),
        changed_sources={str(source): dict(before=original["source_hashes"][str(source)], after=common.sha(source))},
        artifact_hashes={str(evidence):common.sha(evidence)})
    common.save(tmp_path / "plan.resume.json", resumed)
    return tmp_path, original, resumed


def test_resume_uses_separate_strict_freeze(resume_files):
    output, original, resumed = resume_files
    assert common.load_plan(output) == resumed
    common.verify_frozen(common.load_plan(output))
    assert common.read(output / "plan.json") == original
    with pytest.raises(AssertionError, match="Frozen source/input changed"):
        common.verify_frozen(original)
    (output / "run.py").write_text("unrecorded second change\n")
    with pytest.raises(AssertionError, match="Frozen source/input changed"):
        common.verify_frozen(common.load_plan(output))


def test_resume_rejects_protocol_change(resume_files):
    output, _, resumed = resume_files
    resumed["base_config"]["draft_reroute_policy"] = "round_robin"
    common.save(output / "plan.resume.json", resumed)
    with pytest.raises(AssertionError, match="experimental protocol"):
        common.load_plan(output)


def test_resume_cannot_amend_model_code(resume_files):
    output, _, resumed = resume_files
    resumed["resume_provenance"]["changed_sources"][str(output/"model.py")] = dict(before="a",after="b")
    common.save(output / "plan.resume.json", resumed)
    with pytest.raises(AssertionError, match="inference code or inputs"):
        common.load_plan(output)


def test_resume_pins_original_plan_and_evidence(resume_files):
    output, original, _ = resume_files
    (output / "evidence.txt").write_text("changed\n")
    with pytest.raises(AssertionError, match="evidence changed"):
        common.load_plan(output)
    original["model_stats"]["modified"] = []
    common.save(output / "plan.json", original)
    with pytest.raises(AssertionError, match="Original plan changed"):
        common.load_plan(output)


def plan():
    reference = common.read(common.REFERENCE / "plan.json")
    return dict(base_config=reference["configs"]["deepseek"]["A5_dynamic_k"],
                profile_path=str(common.REFERENCE / "calibration/slot_profile.csv"))


def test_matrix_exact_and_paired():
    jobs = common.formal_matrix()
    assert len(jobs) == 42 and sum(j["count"] for j in jobs) == 1930
    assert len({j["label"] for j in jobs}) == 42
    assert all(j["output_tokens"] == 512 for j in jobs if j["dataset"] != "longbench_write")
    assert {j["k"] for j in jobs if j["label"].startswith("fixed/")} == {1, 2, 3, 4, 6, 8}


def test_configs_change_only_planned_fields():
    from nanovllm.config import Config
    from nanovllm.config.file_config import resolve_config, HardwareInfo
    p = plan()
    allowed = {"draft_reroute_policy", "dist_port", "heterogeneous_slots_per_layer", "max_model_len",
               "max_draft_tokens", "verify_cuda_graph_bucket_steps", "kt_capture_bs", *common.FIXED_OVERRIDES}
    for job in common.formal_matrix({b: 26 * (b - 2) for b in common.BUDGETS}, 1040):
        values = common.requested_config(p, job)
        changes = {k for k,v in values.items() if p["base_config"].get(k) != v}
        assert changes <= allowed
        assert values["draft_reroute_policy"] == "drop_miss"
        assert values["spec_enable_prefetch"] and values["cost_auto_calibrate"]
        assert values["heterogeneous_slot_allocation"] == "profile_weighted"
        assert values["prefetch_staging_slots_per_layer"] == 0
        assert not values["engine_profile"] and values["kt_numa_nodes"] == [0]
        cpu = values.pop("cpu_expert_execution_enabled")
        resolved, _, hf = resolve_config(str(common.MODEL), "generic", values,
            hardware=HardwareInfo(("NVIDIA GeForce RTX 4090",), (24.0,)))
        cfg = Config(model=str(common.MODEL), hf_config=hf, cpu_expert_execution_enabled=cpu, **resolved)
        assert cfg.max_draft_tokens == (job["k"] or 6)
        assert job["k"] + 1 in cfg.verify_cuda_graph_bucket_steps if job["k"] else cfg.draft_tpot_min_steps == 3


def test_allocation_reproduces_ablation_and_exact_smaller_budgets():
    p = plan()
    original = common.read(common.REFERENCE / "plan.json")["slots"]["deepseek"]["A5_dynamic_k"]
    assert common.expected_slots(p["profile_path"], 1092) == original
    for total in (338, 520, 728, 910, 1040):
        slots = common.expected_slots(p["profile_path"], total)
        assert sum(slots.values()) == total
        assert set(slots) == {str(i) for i in range(1, 27)}
        assert len(set(slots.values())) > 1


def test_tail_trace_and_accounting():
    def trace(k, a, remaining):
        return dict(sequences=[dict(drafted_tokens=k, accepted_draft_tokens=a, remaining_before=remaining)])
    traces = [trace(4, 4, 6), trace(0, 0, 1)]
    assert common.trace_counts(traces, 4, 7)["accepted"] == 4
    with pytest.raises(AssertionError):
        common.trace_counts([trace(3, 3, 6), trace(1, 1, 2)], 4, 7)
    with pytest.raises(AssertionError):
        common.trace_counts([trace(1, 1, 6)], 0, 3)


def test_metric_denominator_and_quality_not_filtering():
    rows = [dict(decode_sec=5.11, decode_token_intervals=511, generated_output_tokens=512,
                 drafted=500, accepted=400, rounds=111, chosen_k={"4": 111}, tpot_ms=10)] * 2
    assert common.summarize(rows)["tpot_ms"] == pytest.approx(10)
    q = common.quality_flags([1, 100001, 2, 3], "repeated long line here enough\n" * 3, 100001)
    assert q["warning"] and q["post_eos_tokens"] == 2 and not q["quality_judged"]


def test_runtime_config_dtype_is_serializable(tmp_path):
    import torch
    path = tmp_path / "config.json"
    common.save(path, dict(hf_config=dict(dtype=torch.bfloat16), device=torch.device("cpu")))
    assert common.read(path) == {"hf_config":{"dtype":"torch.bfloat16"},"device":"cpu"}


def test_partial_report_validates_counts_and_never_claims_completion(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "common", common)
    spec = importlib.util.spec_from_file_location("rebench_report_test", SUITE / "report.py")
    report = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(report)
    monkeypatch.setattr(report, "plot", lambda *args: None)
    job = common.job_definition("three/mmlu_pro", "mmlu_pro", 70)
    job["limit_bytes"] = 1000
    folder = tmp_path / "formal/three/mmlu_pro"
    prompts = [dict(id=str(i), source_index=i, tokens=[100000, 1]) for i in range(70)]
    common.save(tmp_path / "plan.json", dict(prompts={"mmlu_pro": prompts}))
    common.save(folder / "job.json", job)
    common.save(folder / "complete.json", dict(ok=True, peak_bytes=900))
    common.save(folder / "resolved_config.json", dict(draft_reroute_policy="drop_miss", heterogeneous_slot_allocation="profile_weighted",
        spec_enable_prefetch=True, predictive_segment_direct_active_mode="all", num_kvcache_blocks=25,
        draft_stop_policy="tpot", max_draft_tokens=6, engine_profile=False, spec_profile=False))
    common.save(folder / "memory_final.json", dict(active_expert_slots=1092, routed_gpu_weight_bytes=1092*common.EXPERT_BYTES,
        updater_staging_weight_bytes=0, shared_expert_parameter_bytes=1, slots={"1":42}))
    common.save(folder / "weight_check.json", dict(all_samples_equal=True))
    common.save(folder / "warmup_graph_evidence.json", dict(_replay_draft_graph=1, _run_verify_with_kt_hybrid_segment_graph=1))
    common.save(tmp_path / "accepted.json", {job["label"]:dict(folder=str(folder),job=job)})
    for i in range(70):
        row = dict(sample_id=str(i), source_index=i, prompt_tokens=2, generated_output_tokens=512,
            generated_token_ids=[1]*512, decode_token_intervals=511, ignore_eos=True, temperature=0, top_k=0,top_p=1,
            seed=42+i, prompt_truncated=False, output_validation_error="", accepted=383, drafted=383, rounds=128,
            decode_sec=5.11, tpot_ms=10, chosen_k={"3":127,"2":1},quality=dict(warning=False))
        common.save(folder / f"request_{i:03d}.json",row)
    report.build(tmp_path)
    assert common.read(tmp_path / "audit.json")["complete"] is False
    assert common.read(tmp_path / "audit.json")["requests"] == 70
    with pytest.raises(AssertionError):
        report.build(tmp_path,final=True)
    row["generated_output_tokens"] = 511
    common.save(folder / "request_069.json",row)
    with pytest.raises(AssertionError):
        report.build(tmp_path)
