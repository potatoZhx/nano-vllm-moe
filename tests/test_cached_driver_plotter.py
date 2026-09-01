from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest


REPO = Path(__file__).resolve().parents[1]


def load_script(name: str):
    path = REPO / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def load_path(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def write_csv(path: Path, fields: list[str], rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def test_driver_phase_selection_is_validated_and_canonical() -> None:
    driver = load_script("run_cached_eval_driver")
    assert driver.selected_phases("plot,e1_e5,analyze") == [
        "e1_e5",
        "analyze",
        "plot",
    ]
    assert driver.selected_phases("all") == list(driver.PHASE_ORDER)
    with pytest.raises(ValueError, match="invalid driver phases"):
        driver.selected_phases("e1_e5,unknown")
    with pytest.raises(ValueError, match="duplicates"):
        driver.selected_phases("plot,plot")


def test_full_driver_dry_run_covers_every_phase_without_outputs(
    tmp_path: Path,
    capsys,
) -> None:
    driver = load_script("run_cached_eval_driver")
    root = tmp_path / "dry"
    assert driver.main(["--dry-run", "--phases", "all", "--output-root", str(root)]) == 0
    output = capsys.readouterr().out
    assert [line.split("=", 1)[1] for line in output.splitlines() if line.startswith("[driver] phase=")] == list(driver.PHASE_ORDER)
    assert "run_ablation_ladder.py" in output
    assert "run_sensitivity.py" in output
    assert "bench_verify_boundary_overhead.py" in output
    assert "analyze_mechanism_runs.py" in output
    assert "analyze_overhead.py" in output
    assert "plot_cached_results.py" in output
    assert not root.exists()


def test_smoke_driver_commands_are_small_and_stage_parsers_accept_them(
    tmp_path: Path,
) -> None:
    driver = load_script("run_cached_eval_driver")
    ladder = load_script("run_ablation_ladder")
    sensitivity = load_script("run_sensitivity")
    args = driver.build_parser().parse_args(
        [
            "--smoke",
            "--phases", "all",
            "--output-root", str(tmp_path),
            "--smoke-output-tokens", "7",
            "--smoke-cache-values", "0.1875",
            "--smoke-k-values", "4",
        ]
    )
    e1 = driver.phase_commands("e1_e5", args, tmp_path)[0].argv
    parsed_ladder = ladder.build_parser().parse_args(e1[2:])
    assert parsed_ladder.smoke is True
    assert parsed_ladder.only == "A0_offload,A5_cached"
    assert parsed_ladder.smoke_output_tokens == 7

    cache = driver.phase_commands("e6_cache", args, tmp_path)[0].argv
    parsed_cache = sensitivity.build_parser().parse_args(cache[2:])
    assert parsed_cache.axis == "cache"
    assert parsed_cache.values == "0.1875"
    assert parsed_cache.smoke is True

    k_command = driver.phase_commands("e6_k", args, tmp_path)[0].argv
    parsed_k = sensitivity.build_parser().parse_args(k_command[2:])
    assert parsed_k.axis == "k"
    assert parsed_k.values == "4"
    assert parsed_k.dynamic_reference is True

    boundary = driver.phase_commands("boundary", args, tmp_path)[0]
    assert boundary.guarded_gpu is True
    assert boundary.argv[boundary.argv.index("--output-lens") + 1] == "7"
    assert boundary.argv[boundary.argv.index("--verify-off-max-draft-tokens-values") + 1] == "8"
    boundary_module = load_path(
        "bench_verify_boundary_driver_test",
        REPO / "benchmarks" / "micro" / "bench_verify_boundary_overhead.py",
    )
    parsed_boundary = boundary_module.build_parser().parse_args(boundary.argv[2:])
    assert parsed_boundary.output_lens == "7"
    assert parsed_boundary.skip_existing is True


def test_ladder_resume_requires_parseable_matching_summary(tmp_path: Path) -> None:
    ladder = load_script("run_ablation_ladder")
    run = tmp_path / "case"
    assert ladder.completed_case(run, "mmlu_pro") is False
    write_csv(
        run / "summary.csv",
        ["dataset", "tpot_ms_mean"],
        [{"dataset": "humaneval", "tpot_ms_mean": 30}],
    )
    assert ladder.completed_case(run, "mmlu_pro") is False
    assert ladder.completed_case(run, "humaneval") is False
    profile = run / "case_profiles" / "sample0000.json"
    profile.parent.mkdir()
    profile.write_text("{}", encoding="utf-8")
    assert ladder.completed_case(run, "humaneval") is True
    write_csv(run / "summary.csv", ["tpot_ms_mean"], [{"tpot_ms_mean": 30}])
    assert ladder.completed_case(run, "humaneval") is False
    (run / "summary.csv").write_text("broken\n", encoding="utf-8")
    assert ladder.completed_case(run, "humaneval") is False


def test_ladder_resume_skips_validated_case_without_claiming_resources(
    tmp_path: Path,
    monkeypatch,
) -> None:
    ladder = load_script("run_ablation_ladder")
    root = tmp_path / "ladder"
    run = root / "A0_offload_mt_bench_r0"
    write_csv(
        run / "summary.csv",
        ["dataset", "tpot_ms_mean"],
        [{"dataset": "mt_bench", "tpot_ms_mean": 30}],
    )
    profile = run / "case_profiles" / "sample0000.json"
    profile.parent.mkdir()
    profile.write_text("{}", encoding="utf-8")
    args = ladder.build_parser().parse_args(
        [
            "--smoke",
            "--foreground",
            "--resume",
            "--only", "A0_offload",
            "--datasets", "mt_bench",
            "--output-root", str(root),
        ]
    )
    monkeypatch.setattr(ladder, "validate_inputs", lambda *_args: [])
    wait = MagicMock(side_effect=AssertionError("resume claimed resources"))
    monkeypatch.setattr(ladder, "wait_for_resources", wait)
    assert ladder.run(args) == 0
    wait.assert_not_called()
    status = json.loads((root / "runner.status.json").read_text(encoding="utf-8"))
    assert status["resume_skipped_cases"] == ["A0_offload/mt_bench"]


def sensitivity_manifest(sensitivity, args, root: Path) -> dict:
    points = sensitivity.point_plan(args)
    payload = sensitivity.initial_manifest(args, root, points)
    payload["points"][0].update({"status": "completed", "return_code": 0, "gpu": 2})
    return payload


def test_sensitivity_resume_validates_plan_and_completed_output(tmp_path: Path) -> None:
    sensitivity = load_script("run_sensitivity")
    root = tmp_path / "e6"
    args = sensitivity.build_parser().parse_args(
        [
            "--axis", "cache",
            "--values", "0.1875",
            "--dataset", "mmlu_pro",
            "--output-root", str(root),
            "--resume",
        ]
    )
    with pytest.raises(ValueError, match="requires an existing sensitivity manifest"):
        sensitivity.run(args)
    payload = sensitivity_manifest(sensitivity, args, root)
    record = payload["points"][0]
    write_csv(
        Path(record["output_dir"]) / "summary.csv",
        ["dataset", "tpot_ms_mean"],
        [{"dataset": "mmlu_pro", "tpot_ms_mean": 30}],
    )
    profile = Path(record["output_dir"]) / "case_profiles" / "sample0000.json"
    profile.parent.mkdir()
    profile.write_text("{}", encoding="utf-8")
    path = root / "sensitivity.manifest.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")
    loaded = sensitivity.load_resume_manifest(
        path,
        args,
        root.resolve(),
        sensitivity.point_plan(args),
    )
    assert sensitivity.completed_point(loaded["points"][0], "mmlu_pro") is True
    write_csv(
        Path(record["output_dir"]) / "summary.csv",
        ["tpot_ms_mean"],
        [{"tpot_ms_mean": 30}],
    )
    assert sensitivity.completed_point(loaded["points"][0], "mmlu_pro") is False
    loaded["axis"] = "k"
    path.write_text(json.dumps(loaded), encoding="utf-8")
    with pytest.raises(ValueError, match="axis/dataset"):
        sensitivity.load_resume_manifest(
            path,
            args,
            root.resolve(),
            sensitivity.point_plan(args),
        )


def test_sensitivity_resume_skips_completed_point_without_resources(
    tmp_path: Path,
    monkeypatch,
) -> None:
    sensitivity = load_script("run_sensitivity")
    root = tmp_path / "e6"
    args = sensitivity.build_parser().parse_args(
        [
            "--axis", "cache",
            "--values", "0.1875",
            "--dataset", "mt_bench",
            "--smoke",
            "--foreground",
            "--resume",
            "--output-root", str(root),
        ]
    )
    payload = sensitivity_manifest(sensitivity, args, root.resolve())
    record = payload["points"][0]
    write_csv(
        Path(record["output_dir"]) / "summary.csv",
        ["dataset", "tpot_ms_mean"],
        [{"dataset": "mt_bench", "tpot_ms_mean": 30}],
    )
    profile = Path(record["output_dir"]) / "case_profiles" / "sample0000.json"
    profile.parent.mkdir()
    profile.write_text("{}", encoding="utf-8")
    manifest = root / "sensitivity.manifest.json"
    manifest.write_text(json.dumps(payload), encoding="utf-8")
    monkeypatch.setattr(sensitivity, "validate_inputs", lambda *_args: [])
    wait = MagicMock(side_effect=AssertionError("resume claimed resources"))
    monkeypatch.setattr(sensitivity, "wait_for_resources", wait)
    monkeypatch.setattr(
        sensitivity,
        "collect_results",
        MagicMock(return_value=root / "collected.csv"),
    )
    assert sensitivity.run(args) == 0
    wait.assert_not_called()
    status = json.loads((root / "runner.status.json").read_text(encoding="utf-8"))
    assert status["state"] == "completed"
    assert status["completed_points"] == 1


def test_driver_resume_skips_only_completed_phase_with_valid_outputs(
    tmp_path: Path,
    monkeypatch,
) -> None:
    driver = load_script("run_cached_eval_driver")
    root = tmp_path / "driver"
    png = root / "figures" / "spec.png"
    pdf = root / "figures" / "spec.pdf"
    png.parent.mkdir(parents=True)
    png.write_bytes(b"png")
    pdf.write_bytes(b"pdf")
    (root / "figures" / "figure_manifest.json").write_text(
        json.dumps(
            {
                "plots_written": ["spec"],
                "records": [
                    {"outputs": [{"path": str(png)}, {"path": str(pdf)}]}
                ],
            }
        ),
        encoding="utf-8",
    )
    args = driver.build_parser().parse_args(
        [
            "--smoke",
            "--resume",
            "--phases", "plot",
            "--output-root", str(root),
        ]
    )
    manifest = driver.new_manifest(args, root.resolve(), ["plot"])
    manifest["phases"]["plot"] = {"status": "completed"}
    (root / "driver.manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    execute = MagicMock(side_effect=AssertionError("validated phase reran"))
    monkeypatch.setattr(driver, "run_command", execute)
    assert driver.run(args) == 0
    execute.assert_not_called()
    status = json.loads((root / "driver.status.json").read_text(encoding="utf-8"))
    assert status["state"] == "completed"


def test_driver_resume_requires_existing_manifest(tmp_path: Path) -> None:
    driver = load_script("run_cached_eval_driver")
    root = tmp_path / "driver"
    args = driver.build_parser().parse_args(
        [
            "--smoke",
            "--resume",
            "--phases", "plot",
            "--output-root", str(root),
        ]
    )
    with pytest.raises(ValueError, match="requires an existing driver manifest"):
        driver.run(args)
    assert not root.exists()


def test_driver_accepts_only_terminal_recorded_sensitivity_failures(
    tmp_path: Path,
) -> None:
    driver = load_script("run_cached_eval_driver")
    root = tmp_path / "driver"
    run = root / "runs" / "e6_cache"
    write_csv(
        run / "collected.csv",
        ["axis", "status", "tpot_ms_mean"],
        [
            {"axis": "cache", "status": "completed", "tpot_ms_mean": 30},
            {"axis": "cache", "status": "oom", "tpot_ms_mean": ""},
        ],
    )
    manifest = {
        "points": [
            {"status": "completed"},
            {"status": "oom"},
        ]
    }
    (run / "sensitivity.manifest.json").write_text(
        json.dumps(manifest),
        encoding="utf-8",
    )
    assert driver.terminal_sensitivity_result("e6_cache", root) is True
    manifest["points"][1]["status"] = "running"
    (run / "sensitivity.manifest.json").write_text(
        json.dumps(manifest),
        encoding="utf-8",
    )
    assert driver.terminal_sensitivity_result("e6_cache", root) is False
    assert driver.terminal_sensitivity_result("boundary", root) is False


def plot_args(plotter, root: Path) -> argparse.Namespace:
    return plotter.build_parser().parse_args(
        [
            "--mechanism-dir", str(root / "mechanism"),
            "--e1-csv", str(root / "e1.csv"),
            "--ablation-csv", str(root / "ablation.csv"),
            "--cache-csv", str(root / "cache.csv"),
            "--k-csv", str(root / "k.csv"),
            "--overhead-csv", str(root / "overhead.csv"),
            "--boundary-csv", str(root / "boundary.csv"),
            "--output-dir", str(root / "figures"),
        ]
    )


def write_plot_fixtures(root: Path) -> None:
    write_csv(
        root / "e1.csv",
        ["dataset", "method", "tpot_ms_mean"],
        [
            {"dataset": "mmlu_pro", "method": "Baseline", "tpot_ms_mean": 100},
            {"dataset": "mmlu_pro", "method": "CACHED", "tpot_ms_mean": 30},
        ],
    )
    write_csv(
        root / "mechanism" / "e2_spec_progress.csv",
        ["dataset", "position", "eligible_rounds", "accepted_rounds", "conditional_acceptance"],
        [{"dataset": "mmlu_pro", "position": 1, "eligible_rounds": 1, "accepted_rounds": 1, "conditional_acceptance": 1}],
    )
    write_csv(
        root / "mechanism" / "e2_k_dist.csv",
        ["dataset", "k", "rounds", "fraction", "frac_rounds_pct"],
        [{"dataset": "mmlu_pro", "k": 4, "rounds": 1, "fraction": 1, "frac_rounds_pct": 100}],
    )
    write_csv(
        root / "mechanism" / "e3_cache_behavior.csv",
        ["dataset", "verify_hit_rate", "cpu_routed_frac"],
        [{"dataset": "mmlu_pro", "verify_hit_rate": "", "cpu_routed_frac": 0.5}],
    )
    write_csv(
        root / "mechanism" / "e4_latency_breakdown.csv",
        ["dataset", "component", "busy_ms_per_round"],
        [{"dataset": "mmlu_pro", "component": "draft", "busy_ms_per_round": 10}],
    )
    write_csv(
        root / "ablation.csv",
        ["label", "dataset", "tpot_ms_mean", "mal"],
        [
            {"label": "A0_offload", "dataset": "mmlu_pro", "tpot_ms_mean": 40, "mal": 0},
            {"label": "A5_cached", "dataset": "mmlu_pro", "tpot_ms_mean": 30, "mal": 4},
        ],
    )
    sensitivity_fields = ["axis", "label", "kind", "value", "status", "tpot_ms_mean"]
    write_csv(
        root / "cache.csv",
        sensitivity_fields,
        [{"axis": "cache", "label": "ratio0p1875", "kind": "fixed", "value": 0.1875, "status": "completed", "tpot_ms_mean": 40}],
    )
    write_csv(
        root / "k.csv",
        sensitivity_fields,
        [
            {"axis": "k", "label": "k4", "kind": "fixed", "value": 4, "status": "completed", "tpot_ms_mean": 30},
            {"axis": "k", "label": "dynamic", "kind": "dynamic", "value": "dynamic", "status": "completed", "tpot_ms_mean": 29},
        ],
    )
    write_csv(
        root / "overhead.csv",
        [
            "dataset",
            "draft_prefetch_visible_ms_per_round",
            "verify_prefetch_visible_ms_per_round",
            "verify_prefetch_bookkeeping_ms_per_round",
            "background_update_busy_ms_per_round",
        ],
        [{"dataset": "mmlu_pro", "draft_prefetch_visible_ms_per_round": 10, "verify_prefetch_visible_ms_per_round": 2, "verify_prefetch_bookkeeping_ms_per_round": 1, "background_update_busy_ms_per_round": 20}],
    )
    write_csv(
        root / "boundary.csv",
        ["prefetch_on_k", "verify_off_k", "verify_delta_ms", "cpu_work_delta_pct"],
        [{"prefetch_on_k": 12, "verify_off_k": 8, "verify_delta_ms": 1.5, "cpu_work_delta_pct": 1}],
    )


def test_plotter_auto_discovers_complete_local_inputs_and_preserves_missing(
    tmp_path: Path,
) -> None:
    plotter = load_script("plot_cached_results")
    write_plot_fixtures(tmp_path)
    args = plot_args(plotter, tmp_path)
    assert plotter.selected_plots(args) == list(plotter.PLOT_NAMES)
    rows = plotter.read_rows(
        tmp_path / "mechanism" / "e3_cache_behavior.csv",
        {"dataset", "verify_hit_rate"},
    )
    assert plotter.optional_float(rows[0], "verify_hit_rate") is None
    assert plotter.optional_float(rows[0], "cpu_routed_frac") == pytest.approx(0.5)
    with pytest.raises(ValueError, match="non-finite"):
        plotter.optional_float({"value": "nan"}, "value")


def test_plotter_explicit_missing_input_is_not_silently_selected(tmp_path: Path) -> None:
    plotter = load_script("plot_cached_results")
    args = plot_args(plotter, tmp_path)
    args.only = "spec"
    assert plotter.selected_plots(args) == ["spec"]
    with pytest.raises(FileNotFoundError, match="missing or empty"):
        plotter.read_rows(tmp_path / "missing.csv", {"dataset"})
