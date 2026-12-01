from __future__ import annotations

import csv
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from benchmarks.eval_tpot.config import parse_args as parse_benchmark_args


REPO = Path(__file__).resolve().parents[1]


def load_script(name: str):
    path = REPO / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def test_e6_point_plans_cover_both_axes_and_dynamic_reference() -> None:
    sensitivity = load_script("run_sensitivity")
    cache_args = sensitivity.build_parser().parse_args(["--axis", "cache"])
    cache_points = sensitivity.point_plan(cache_args)
    assert [point.value for point in cache_points] == list(sensitivity.CACHE_VALUES)
    assert all(point.kind == "fixed" for point in cache_points)

    k_args = sensitivity.build_parser().parse_args(["--axis", "k"])
    k_points = sensitivity.point_plan(k_args)
    assert [point.value for point in k_points[:-1]] == list(sensitivity.K_VALUES)
    assert k_points[-1] == sensitivity.SensitivityPoint(
        label="dynamic",
        kind="dynamic",
        value="dynamic",
    )

    no_dynamic = sensitivity.build_parser().parse_args(
        ["--axis", "k", "--no-dynamic-reference"]
    )
    assert all(point.kind == "fixed" for point in sensitivity.point_plan(no_dynamic))


@pytest.mark.parametrize("value", ["0", "1", "-0.1", "1.2"])
def test_e6_rejects_invalid_cache_values(value: str) -> None:
    sensitivity = load_script("run_sensitivity")
    with pytest.raises(ValueError, match="cache ratio"):
        sensitivity.normalized_values("cache", value)


@pytest.mark.parametrize("value", ["0", "-1", "2.5", "02"])
def test_e6_rejects_invalid_k_values(value: str) -> None:
    sensitivity = load_script("run_sensitivity")
    with pytest.raises(ValueError, match="draft K"):
        sensitivity.normalized_values("k", value)


def test_e6_commands_parse_with_unified_config_and_correct_protocol(tmp_path: Path) -> None:
    sensitivity = load_script("run_sensitivity")

    cache_args = sensitivity.build_parser().parse_args(
        ["--axis", "cache", "--values", "0.1875"]
    )
    cache_point = sensitivity.point_plan(cache_args)[0]
    cache_command = sensitivity.build_command(
        cache_args,
        cache_point,
        result_dir=tmp_path / "cache",
        port=38310,
    )
    parsed_cache = parse_benchmark_args(cache_command[2:])
    assert parsed_cache.engine_config == "cached"
    assert parsed_cache.cache_ratios == "0.1875"
    assert parsed_cache.max_draft_tokens_values == "12"
    assert parsed_cache.draft_stop_policy == "none"

    k_args = sensitivity.build_parser().parse_args(
        ["--axis", "k", "--values", "4"]
    )
    fixed, dynamic = sensitivity.point_plan(k_args)
    fixed_command = sensitivity.build_command(
        k_args,
        fixed,
        result_dir=tmp_path / "fixed",
        port=38311,
    )
    parsed_fixed = parse_benchmark_args(fixed_command[2:])
    assert parsed_fixed.cache_ratios == "0.3125"
    assert parsed_fixed.max_draft_tokens_values == "4"
    assert parsed_fixed.draft_stop_policy == "none"

    dynamic_command = sensitivity.build_command(
        k_args,
        dynamic,
        result_dir=tmp_path / "dynamic",
        port=38312,
    )
    parsed_dynamic = parse_benchmark_args(dynamic_command[2:])
    assert parsed_dynamic.optimized_config == "k12_transfer_step"
    assert parsed_dynamic.draft_tpot_verify_model_path == str(
        sensitivity.DEFAULT_VERIFY_COST_ARTIFACT
    )


def test_e6_dry_run_includes_dynamic_without_resources_or_outputs(
    tmp_path: Path,
    monkeypatch,
    capsys,
) -> None:
    sensitivity = load_script("run_sensitivity")
    root = tmp_path / "dry"
    args = sensitivity.build_parser().parse_args(
        [
            "--axis",
            "k",
            "--values",
            "2,4",
            "--dry-run",
            "--output-root",
            str(root),
        ]
    )
    wait = MagicMock(side_effect=AssertionError("dry-run touched resources"))
    monkeypatch.setattr(sensitivity, "wait_for_resources", wait)
    assert sensitivity.run(args) == 0
    assert "[sens] dynamic:" in capsys.readouterr().out
    wait.assert_not_called()
    assert not root.exists()


def test_e6_full_run_defaults_to_disconnect_safe_detach(
    tmp_path: Path,
    monkeypatch,
) -> None:
    sensitivity = load_script("run_sensitivity")
    args = sensitivity.build_parser().parse_args(
        [
            "--axis",
            "cache",
            "--values",
            "0.125",
            "--output-root",
            str(tmp_path / "out"),
        ]
    )
    launched = MagicMock(return_value=0)
    monkeypatch.setattr(sensitivity, "launch_detached", launched)
    assert sensitivity.run(args) == 0
    launched.assert_called_once()


def test_e6_classifies_common_cuda_oom_spellings() -> None:
    sensitivity = load_script("run_sensitivity")
    assert sensitivity.classify_failure("torch.OutOfMemoryError: CUDA out of memory") == "oom"
    assert sensitivity.classify_failure("CUBLAS_STATUS_ALLOC_FAILED") == "oom"
    assert sensitivity.classify_failure("output validation failed") == "failed"


def test_e6_records_oom_and_continues_to_next_point(
    tmp_path: Path,
    monkeypatch,
) -> None:
    sensitivity = load_script("run_sensitivity")
    root = tmp_path / "run"
    args = sensitivity.build_parser().parse_args(
        [
            "--axis",
            "k",
            "--values",
            "2,4",
            "--no-dynamic-reference",
            "--dataset",
            "mt_bench",
            "--smoke",
            "--output-root",
            str(root),
        ]
    )
    monkeypatch.setattr(sensitivity, "validate_inputs", lambda *_args: [])
    gpu_requests: list[str] = []

    def select_gpu(current_args):
        gpu_requests.append(str(current_args.gpu))
        return 3

    monkeypatch.setattr(sensitivity, "wait_for_resources", select_gpu)
    monkeypatch.setattr(sensitivity, "collect_results", MagicMock(return_value=root / "collected.csv"))
    calls = 0

    def fake_run(_command, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            kwargs["stdout"].write("torch.OutOfMemoryError: CUDA out of memory\n")
            kwargs["stdout"].flush()
            return SimpleNamespace(returncode=1)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(sensitivity.subprocess, "run", fake_run)
    assert sensitivity.run(args) == 1
    assert gpu_requests == ["auto", "3"]
    manifest = json.loads(
        (root / "sensitivity.manifest.json").read_text(encoding="utf-8")
    )
    assert [point["status"] for point in manifest["points"]] == ["oom", "completed"]
    status = json.loads((root / "runner.status.json").read_text(encoding="utf-8"))
    assert status["state"] == "completed_with_failures"
    assert status["failed_points"] == 1


def write_completed_point(run_dir: Path) -> None:
    profiles = run_dir / "case_profiles"
    profiles.mkdir(parents=True)
    with (run_dir / "summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=[
                "dataset",
                "tpot_ms_mean",
                "tpot_ms_p50",
                "tpot_ms_p90",
                "tpot_ms_p99",
            ],
        )
        writer.writeheader()
        writer.writerow(
            {
                "dataset": "mmlu_pro",
                "tpot_ms_mean": "29.0",
                "tpot_ms_p50": "28.0",
                "tpot_ms_p90": "31.0",
                "tpot_ms_p99": "34.0",
            }
        )
    (profiles / "sample0000.json").write_text(
        json.dumps(
            {
                "spec_step_traces": [{}, {}],
                "model_spec_draft_tokens_total": 8,
                "model_spec_accepted_tokens_total": 6,
                "model_spec_run_verify_calls": 2,
                "model_prefetch_published_bytes": 8_000_000,
            }
        ),
        encoding="utf-8",
    )


def test_e6_collector_preserves_completed_oom_and_pending_rows(tmp_path: Path) -> None:
    collector = load_script("collect_sensitivity")
    completed = tmp_path / "k4_r0"
    write_completed_point(completed)
    manifest = {
        "schema_version": 1,
        "axis": "k",
        "dataset": "mmlu_pro",
        "points": [
            {
                "label": "k4",
                "kind": "fixed",
                "value": "4",
                "status": "completed",
                "return_code": 0,
                "duration_sec": 12.5,
                "gpu": 1,
                "output_dir": str(completed),
            },
            {
                "label": "k12",
                "kind": "fixed",
                "value": "12",
                "status": "oom",
                "return_code": 1,
                "output_dir": str(tmp_path / "k12_r0"),
                "error_tail": "CUDA out of memory",
            },
            {
                "label": "dynamic",
                "kind": "dynamic",
                "value": "dynamic",
                "status": "pending",
                "return_code": None,
                "output_dir": str(tmp_path / "dynamic_r0"),
            },
        ],
    }
    path = tmp_path / "sensitivity.manifest.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")

    rows = collector.collect_manifest_rows(path, allow_incomplete=True)
    assert [row["status"] for row in rows] == ["completed", "oom", "pending"]
    assert rows[0]["tpot_ms_mean"] == "29.0"
    assert rows[0]["mal"] == "3.000"
    assert rows[0]["mb_per_token"] == "1.000"
    assert rows[1]["error"] == "CUDA out of memory"
    assert rows[2]["tpot_ms_mean"] == ""
    with pytest.raises(ValueError, match="incomplete"):
        collector.collect_manifest_rows(path, allow_incomplete=False)


def test_e6_collector_never_accepts_completed_point_without_results(
    tmp_path: Path,
) -> None:
    collector = load_script("collect_sensitivity")
    path = tmp_path / "sensitivity.manifest.json"
    path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "axis": "cache",
                "dataset": "mmlu_pro",
                "points": [
                    {
                        "label": "ratio0p25",
                        "kind": "fixed",
                        "value": "0.25",
                        "status": "completed",
                        "return_code": 0,
                        "output_dir": str(tmp_path / "missing"),
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(FileNotFoundError, match="completed point"):
        collector.collect_manifest_rows(path, allow_incomplete=True)
