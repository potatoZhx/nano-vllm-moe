"""Exercise final auditing with a complete synthetic 480-request suite."""
import importlib.util
from pathlib import Path
import subprocess
import sys

import pytest

SUITE = Path(__file__).resolve().parents[1] / "experiments/ablation_v2_mt40_20260921"
sys.path.insert(0, str(SUITE))
spec = importlib.util.spec_from_file_location("ablation_v2_report_tested", SUITE / "report.py")
report = importlib.util.module_from_spec(spec)
spec.loader.exec_module(report)


def synthetic_suite(root):
    prompts = [dict(id=i, tokens=[1, 2], text=f"Prompt {i}") for i in range(40)]
    plan = dict(prompts={m: prompts for m in report.MODELS}, slots={m: {} for m in report.MODELS})
    for model in report.MODELS:
        for index, rung in enumerate(report.RUNGS):
            slots = {"1": 0 if index < 2 else 42}
            plan["slots"][model][rung] = slots
            folder = root / "formal" / model / rung
            report.save(folder / "status.json", dict(state="complete"))
            report.save(folder / "resolved_config.json", dict(heterogeneous_gpu_cache_enabled=index >= 2,
                heterogeneous_slot_allocation="profile_weighted" if index >= 4 else "uniform",
                spec_enable_prefetch=index >= 4, enforce_eager=index == 0, num_kvcache_blocks=25,
                kt_num_threads=16, max_draft_tokens=4 if index < 5 else 9))
            trace = []
            if index >= 2:
                for remaining in range(511, 0, -5):
                    k = min(4, remaining-1)
                    trace.append(dict(sequences=[dict(drafted_tokens=k, accepted_draft_tokens=k, remaining_before=remaining)]))
            drafted = sum(t["sequences"][0]["drafted_tokens"] for t in trace)
            hist = {"4": 102, "0": 1} if trace else {}
            rows = []
            for i, prompt in enumerate(prompts):
                row = dict(sample_id=i, prompt_tokens=2, generated_output_tokens=512, generated_token_ids=[i]*512,
                    generated_text="Synthetic output, not a measured model response.", decode_sec=5.11,
                    decode_token_intervals=511, output_validation_error=None, tpot_ms=10.0,
                    chosen_k=hist, drafted=drafted, accepted=drafted, rounds=len(trace), max_repeated_token_run=512)
                report.save(folder / f"request_{i:03d}.json", row)
                report.save(folder / f"trace_{i:03d}.json", trace)
                rows.append(row)
            summary = report.legacy.summarize_rows(rows)
            report.save(folder / "summary.json", dict(**summary, complete=True,
                memory=dict(slots=slots, active_expert_slots=sum(slots.values()),
                            routed_gpu_weight_bytes=0 if index < 2 else 100, fallback_staging_bytes=0),
                weight_check=dict(no_routed_gpu_weights=index < 2, all_samples_equal=True),
                graph_evidence=({"_replay_standard_graph": 31} if index == 1 else
                    {"_replay_draft_graph": 40, "_run_verify_with_kt_hybrid_segment_graph": 10}
                    if index >= 2 else {})))
    report.save(root / "plan.json", plan)


def test_audit_and_plot_end_to_end(tmp_path):
    synthetic_suite(tmp_path)
    _, summaries, quality, outputs, _ = report.audit(tmp_path)
    assert len(summaries) == len(quality) == 12 and len(outputs) == 480
    subprocess.run([report.PLOT_PYTHON, str(SUITE / "report.py"), "--output", str(tmp_path)], check=True)
    for name in ("report.md", "summary.csv", "ablation.png", "ablation.pdf", "ablation.svg"):
        assert (tmp_path / name).stat().st_size > 0
    assert report.read(tmp_path / "audit.json")["quality_judged"] is False
    # A partial run and corrupted token accounting must not produce a success audit.
    folder = tmp_path / "formal/qwen" / report.RUNGS[0]
    report.save(folder / "status.json", dict(state="running"))
    with pytest.raises(AssertionError):
        report.audit(tmp_path)
    report.save(folder / "status.json", dict(state="complete"))
    path = folder / "request_000.json"
    row = report.read(path)
    row["decode_token_intervals"] = 512
    report.save(path, row)
    with pytest.raises(AssertionError):
        report.audit(tmp_path)


def test_sparse_counter_still_requires_verify_replay(tmp_path):
    synthetic_suite(tmp_path)
    path = tmp_path / "formal/qwen" / report.RUNGS[2] / "summary.json"
    summary = report.read(path)
    summary["graph_evidence"] = {"_replay_draft_graph": 40}
    report.save(path, summary)
    with pytest.raises(AssertionError):
        report.audit(tmp_path)
    summary["graph_evidence"]["_run_verify_with_kt_hybrid_graph"] = 10
    report.save(path, summary)
    report.audit(tmp_path)
