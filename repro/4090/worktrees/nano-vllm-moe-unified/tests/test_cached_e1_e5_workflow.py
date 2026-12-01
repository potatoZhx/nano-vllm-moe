from __future__ import annotations

import csv
import importlib
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from benchmarks.eval_tpot.config import parse_args as parse_benchmark_args
from benchmarks.eval_tpot.runtime import build_llm_kwargs, resolved_runtime_config


REPO = Path(__file__).resolve().parents[1]


def load_script(name: str):
    path = REPO / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def test_resource_guard_parses_disjoint_cpu_ranges() -> None:
    guard = load_script("exp_resource_guard")
    assert guard.parse_cpu_list("0-2,8,10-11", cpu_count=16) == [0, 1, 2, 8, 10, 11]
    with pytest.raises(ValueError, match="duplicates"):
        guard.parse_cpu_list("0-2,2", cpu_count=16)
    with pytest.raises(ValueError, match="descending"):
        guard.parse_cpu_list("4-2", cpu_count=16)
    with pytest.raises(ValueError, match="outside"):
        guard.parse_cpu_list("16", cpu_count=16)


def test_resource_guard_auto_selects_only_process_free_gpu() -> None:
    guard = load_script("exp_resource_guard")
    states = [
        guard.GpuState(0, "0000:01:00.0", 1.0, 0.0),
        guard.GpuState(1, "0000:02:00.0", 1.0, 0.0),
    ]
    selected, reasons = guard.choose_gpu(
        "auto",
        states=states,
        busy_buses={"0000:01:00.0"},
        memory_limit_mb=1000,
        utilization_limit=5,
    )
    assert selected == states[1]
    assert reasons == ["GPU 0: compute process attached"]


def test_resource_guard_uses_mb_option_and_checks_hottest_core(monkeypatch, capsys) -> None:
    guard = load_script("exp_resource_guard")
    monkeypatch.setattr(
        guard,
        "query_gpu_states",
        lambda: [guard.GpuState(2, "0000:03:00.0", 8.0, 0.0)],
    )
    monkeypatch.setattr(guard, "query_busy_gpu_buses", lambda: set())
    monkeypatch.setattr(
        guard,
        "cpu_busy_percentages",
        lambda _cpus, sample_sec: {0: 2.0, 1: 80.0},
    )
    assert guard.main(
        [
            "--gpu", "2",
            "--cpus", "0-1",
            "--gpu-mem-limit-mb", "100",
            "--cpu-busy-limit", "90",
            "--cpu-core-busy-limit", "50",
            "--sample-sec", "0",
        ]
    ) == 1
    assert "hottest CPU busy" in capsys.readouterr().out


def test_ladder_builds_all_rungs_on_unified_config(tmp_path: Path) -> None:
    ladder = load_script("run_ablation_ladder")
    args = ladder.build_parser().parse_args(
        [
            "--dry-run",
            "--output-root", str(tmp_path / "out"),
            "--verify-cost-artifact", str(tmp_path / "ignored-v3.json"),
        ]
    )
    (tmp_path / "ignored-v3.json").write_text("{}", encoding="utf-8")
    assert ladder.selected_rungs(args) == list(ladder.RUNG_NAMES)
    for index, rung in enumerate(ladder.RUNG_NAMES):
        command = ladder.build_command(
            args,
            rung=rung,
            dataset="mmlu_pro",
            result_dir=tmp_path / rung,
            port=38110 + index,
        )
        parsed = parse_benchmark_args(command[2:])
        assert parsed.engine_config == "cached"
        assert parsed.model_path == "/data1/models/Qwen3-30B-A3B"
        if rung in {"A4_adaptk", "A5_cached"}:
            assert parsed.draft_tpot_verify_model_path == str(
                tmp_path / "ignored-v3.json"
            )
    assert args.dry_run is True


def test_ladder_dry_run_never_checks_or_claims_resources(tmp_path: Path, monkeypatch) -> None:
    ladder = load_script("run_ablation_ladder")
    args = ladder.build_parser().parse_args(
        [
            "--dry-run",
            "--only", "A0_offload,A5_cached",
            "--datasets", "mmlu_pro,humaneval",
            "--output-root", str(tmp_path / "out"),
            "--verify-cost-artifact", str(tmp_path / "missing.json"),
        ]
    )
    wait = MagicMock(side_effect=AssertionError("dry-run touched resources"))
    monkeypatch.setattr(ladder, "wait_for_resources", wait)
    assert ladder.run(args) == 0
    wait.assert_not_called()
    assert not (tmp_path / "out").exists()


def test_full_ladder_defaults_to_disconnect_safe_detach(tmp_path: Path, monkeypatch) -> None:
    ladder = load_script("run_ablation_ladder")
    verify_cost = tmp_path / "verify.json"
    verify_cost.write_text("{}", encoding="utf-8")
    args = ladder.build_parser().parse_args(
        [
            "--only", "A0_offload",
            "--output-root", str(tmp_path / "out"),
            "--verify-cost-artifact", str(verify_cost),
        ]
    )
    launched = MagicMock(return_value=0)
    monkeypatch.setattr(ladder, "launch_detached", launched)
    assert ladder.run(args) == 0
    launched.assert_called_once()


def test_detached_launch_persists_pid_log_and_status(tmp_path: Path, monkeypatch) -> None:
    ladder = load_script("run_ablation_ladder")
    args = ladder.build_parser().parse_args(["--detach", "--smoke"])
    args._effective_argv = [
        "--detach",
        "--smoke",
        "--only",
        "A5_cached",
        "--datasets",
        "mmlu_pro,mt_bench,humaneval",
    ]
    process = SimpleNamespace(pid=4321)
    popen = MagicMock(return_value=process)
    monkeypatch.setattr(ladder.subprocess, "Popen", popen)
    monkeypatch.setattr(ladder.sys, "argv", ["run_cached_a5.py", "--detach"])

    assert ladder.launch_detached(args, tmp_path) == 0

    assert (tmp_path / "runner.pid").read_text(encoding="utf-8") == "4321\n"
    status = json.loads((tmp_path / "runner.status.json").read_text(encoding="utf-8"))
    assert status["state"] == "launched"
    assert status["pid"] == 4321
    assert status["return_code"] is None
    assert (tmp_path / "runner.log").is_file()
    assert popen.call_args.kwargs["start_new_session"] is True
    child_command = popen.call_args.args[0]
    assert "--detach" not in child_command
    assert child_command[-4:] == [
        "--only",
        "A5_cached",
        "--datasets",
        "mmlu_pro,mt_bench,humaneval",
    ]


def test_ladder_reuses_suite_mmlu_parquet_conversion(
    tmp_path: Path,
    monkeypatch,
) -> None:
    ladder = load_script("run_ablation_ladder")
    suite = importlib.import_module("scripts.run_eval_workload_tpot_suite")
    parquet = tmp_path / "validation.parquet"
    parquet.write_bytes(b"fixture")
    prepared = tmp_path / "inputs" / "mmlu.jsonl"

    def fake_ensure(converter_args, root):
        assert converter_args.mmlu_pro_path == ""
        assert converter_args.mmlu_pro_parquet == str(parquet)
        assert converter_args.cpu_list == "32-63"
        assert root == tmp_path
        return prepared, {"status": "converted"}

    monkeypatch.setattr(suite, "ensure_mmlu_jsonl", fake_ensure)
    args = ladder.build_parser().parse_args(
        [
            "--mmlu-pro-path",
            str(parquet),
            "--cpus",
            "32-63",
        ]
    )
    assert ladder.prepare_mmlu_input(args, tmp_path) == prepared


def write_fixture_run(root: Path) -> None:
    run = root / "raw_a5" / "datasets" / "mmlu_pro"
    profiles = run / "case_profiles"
    profiles.mkdir(parents=True)
    with (run / "summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=[
                "dataset", "tpot_ms_mean", "tpot_ms_p50", "tpot_ms_p90", "tpot_ms_p99"
            ],
        )
        writer.writeheader()
        writer.writerow(
            {
                "dataset": "mmlu_pro",
                "tpot_ms_mean": "31.0",
                "tpot_ms_p50": "30.0",
                "tpot_ms_p90": "35.0",
                "tpot_ms_p99": "40.0",
            }
        )
    (profiles / "sample0000.json").write_text(
        json.dumps(
            {
                "spec_step_traces": [{}, {}],
                "model_spec_draft_tokens_total": 6,
                "model_spec_accepted_tokens_total": 4,
                "model_spec_run_verify_calls": 2,
                "model_verify_pre_transfer_cache_miss_sum": 2,
                "model_verify_pre_transfer_active_count_sum": 10,
                "model_verify_execution_cpu_routes_sum": 4,
                "model_verify_execution_active_routes_sum": 8,
                "model_prefetch_published_bytes": 6_000_000,
            }
        ),
        encoding="utf-8",
    )


def test_collector_honors_documented_label_map_and_metrics(tmp_path: Path) -> None:
    collector = load_script("collect_eval_runs")
    write_fixture_run(tmp_path)
    (tmp_path / "inputs").mkdir()
    rows = collector.collect_rows(
        tmp_path,
        datasets=["mmlu_pro"],
        label_map="A5_cached=raw_a5",
    )
    assert rows == [
        {
            "label": "A5_cached",
            "dataset": "mmlu_pro",
            "tpot_ms_mean": "31.0",
            "tpot_ms_p50": "30.0",
            "tpot_ms_p90": "35.0",
            "tpot_ms_p99": "40.0",
            "rounds": "2",
            "drafted_mean": "3.000",
            "mal": "2.000",
            "token_acceptance": "0.6667",
            "verify_hit_rate": "0.8000",
            "cpu_routed_frac": "0.5000",
            "mb_per_token": "1.000",
        }
    ]


def test_eval_benchmark_forwards_file_driven_engine_profile(tmp_path: Path) -> None:
    args = parse_benchmark_args(
        [
            "--output-dir", str(tmp_path),
            "--request-mode", "per_layer_slots",
            "--optimized-config", "none",
            "--engine-config", "cached",
            "--draft-stop-policy", "none",
            "--acceptance-predictor-enabled", "false",
        ]
    )
    case = {
        "cache_ratio": 0.25,
        "segment_size": 12,
        "allocation_mode": "uniform",
        "max_draft_tokens": 4,
    }
    kwargs = build_llm_kwargs(args, case, 0, num_experts=128)
    assert "config" not in kwargs
    assert resolved_runtime_config(args)["engine_config"] == "cached"


def test_a5_suite_forwards_engine_profile_and_artifact(tmp_path: Path) -> None:
    suite = load_script("run_eval_workload_tpot_suite")
    artifact = tmp_path / "verify-cost.json"
    args = suite.build_parser().parse_args(
        [
            "--suite-config", "k12_transfer_step",
            "--output-dir", str(tmp_path / "out"),
            "--datasets", "mmlu_pro",
            "--engine-config", "cached",
            "--verify-cost-artifact", str(artifact),
        ]
    )
    command = suite.benchmark_command(
        args,
        "mmlu_pro",
        tmp_path / "result",
        mmlu_pro_path=tmp_path / "mmlu.jsonl",
    )
    assert command[command.index("--engine-config") + 1] == "cached"
    assert command[command.index("--draft-tpot-verify-model-path") + 1] == str(
        artifact
    )
