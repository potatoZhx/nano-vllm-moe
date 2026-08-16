#!/usr/bin/env python3
"""Refactor smoke gate for the nano-vllm-moe structural refactor.

Modes
-----
record   Run nothing; parse the existing baseline benchmark output produced by
         ``scripts/refactor_baseline.sh both`` into
         ``results/refactor_baseline/baseline.json`` (together with the pytest
         subset state).
check    (default) Run the pytest CPU subset plus a short k12_transfer_step
         benchmark and compare against ``baseline.json``.

Gates
-----
1. pytest: no NEW failing tests vs the recorded ``known_failures``.
2. benchmark (k12_transfer_step — the current best policy, full machinery):
   - ``tpot_ms_mean`` not SLOWER than baseline by more than ``--tolerance``
     (one-sided: faster always passes; the engine is not bit-deterministic
     across runs under temperature sampling, so small deltas are noise);
   - ``ok_count`` == sample count, no ``output_validation_error`` in any row,
     every request generated the full output length;
   - per-request ``outputs_digest`` match ratio is reported for information
     only (expect ~0: temperature sampling is nondeterministic run-to-run).

``--reuse-smoke`` re-evaluates the latest ``_smoke`` benchmark output instead
of launching a new run (useful right after editing this script).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
BASELINE_DIR = REPO_ROOT / "results" / "refactor_baseline"
BASELINE_JSON = BASELINE_DIR / "baseline.json"
SMOKE_OUT_ROOT = BASELINE_DIR / "_smoke"
BENCH_LOG = SMOKE_OUT_ROOT / "bench.log"

# CPU-runnable unit tests (no model download, no CUDA graph capture).
TEST_SUBSET = [
    "tests/test_mode_config.py",
    "tests/test_config_prefetch.py",
    "tests/test_config_predictive_prefetch.py",
    "tests/test_llm_engine_mode_dispatch.py",
    "tests/test_block_manager_draft.py",
    "tests/test_cache_strategy.py",
    "tests/test_draft_scheduler.py",
    "tests/test_acceptance.py",
    "tests/test_eval_tpot_config.py",
    "tests/test_bench_eval_workload_tpot.py",
    "tests/test_cpu_expert_weights.py",
]

SUMMARY_FIELDS = (
    "tpot_ms_mean",
    "tpot_ms_p50",
    "tpot_ms_p90",
    "tpot_ms_p99",
    "decode_tok_s_mean",
    "throughput_output_tok_s_mean",
    "ok_count",
    "sample_count",
)


def git_state() -> dict:
    def run(*args: str) -> str:
        try:
            return subprocess.run(
                ["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, check=True
            ).stdout.strip()
        except subprocess.CalledProcessError:
            return ""
    return {
        "head": run("rev-parse", "HEAD"),
        "branch": run("branch", "--show-current"),
        "dirty": bool(run("status", "--porcelain")),
    }


def run_pytest() -> dict:
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "--no-header", *TEST_SUBSET],
        cwd=REPO_ROOT, capture_output=True, text=True,
    )
    failures: list[str] = []
    passed = 0
    for line in proc.stdout.splitlines():
        line = line.strip()
        if line.startswith("FAILED "):
            nodeid = line[len("FAILED "):].strip()
            failures.append(nodeid.split(" ")[0])
        if line.startswith("ERROR "):
            failures.append(line[len("ERROR "):].strip().split(" ")[0])
        if " passed" in line or " failed" in line:
            tail = line
    for chunk in tail.replace("=", " ").split():
        if chunk.isdigit():
            passed = int(chunk)  # last number on the summary line: total run
            break
    return {
        "exit_code": proc.returncode,
        "failures": sorted(set(failures)),
        "summary_line": tail.strip(),
    }


def run_benchmark(out_root: Path) -> Path:
    out_root.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env["REFACTOR_BASELINE_OUT_ROOT"] = str(out_root)
    with BENCH_LOG.open("w", encoding="utf-8") as log:
        proc = subprocess.run(
            ["bash", "scripts/refactor_baseline.sh", "k12"],
            cwd=REPO_ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
        )
    if proc.returncode != 0:
        raise RuntimeError(
            f"benchmark failed with exit code {proc.returncode}; see {BENCH_LOG}"
        )
    case_dir = out_root / "k12_transfer_step_mmlu24"
    if not (case_dir / "summary.csv").is_file():
        raise RuntimeError(f"missing {case_dir}/summary.csv; see {BENCH_LOG}")
    return case_dir


def parse_case(case_dir: Path) -> dict:
    with (case_dir / "summary.csv").open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise RuntimeError(f"empty summary.csv in {case_dir}")
    summary = {k: rows[0].get(k, "") for k in SUMMARY_FIELDS}
    summary["case_name"] = rows[0].get("case_name", "")
    with (case_dir / "rows.csv").open(newline="", encoding="utf-8") as f:
        req_rows = list(csv.DictReader(f))
    ordered = sorted(req_rows, key=lambda r: int(r.get("sample_index", 0)))
    digests = [(int(r["sample_index"]), r.get("outputs_digest", "")) for r in ordered]
    validation = {
        "validation_errors": sum(1 for r in req_rows if r.get("output_validation_error")),
        "fixed_length_ok": sum(1 for r in req_rows if r.get("output_fixed_length_ok") == "True"),
        "generated_tokens": [int(r.get("generated_output_tokens", 0)) for r in ordered],
        "expected_tokens": int(rows[0].get("max_output_tokens", 0)) or None,
    }
    return {
        "summary": summary,
        "digests": digests,
        "validation": validation,
        "num_rows": len(req_rows),
    }


def record() -> None:
    k6_dir = BASELINE_DIR / "k6_vpb4_mmlu24"
    k12_dir = BASELINE_DIR / "k12_transfer_step_mmlu24"
    for d in (k6_dir, k12_dir):
        if not (d / "summary.csv").is_file():
            raise SystemExit(f"missing baseline output {d}/summary.csv — run scripts/refactor_baseline.sh both first")
    pytest_state = run_pytest()
    baseline = {
        "recorded_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "git": git_state(),
        "pytest": {"failures": pytest_state["failures"], "summary_line": pytest_state["summary_line"]},
        "k6_vpb4": parse_case(k6_dir),
        "k12_transfer_step": parse_case(k12_dir),
    }
    BASELINE_JSON.write_text(json.dumps(baseline, indent=2), encoding="utf-8")
    print(f"recorded baseline -> {BASELINE_JSON}")
    print(f"  pytest failures tolerated: {len(pytest_state['failures'])}")
    print(f"  k12 tpot_ms_mean: {baseline['k12_transfer_step']['summary']['tpot_ms_mean']}")
    print(f"  k6  tpot_ms_mean: {baseline['k6_vpb4']['summary']['tpot_ms_mean']}")


def check(tolerance: float, skip_tests: bool, skip_bench: bool, reuse_smoke: bool = False) -> int:
    if not BASELINE_JSON.is_file():
        raise SystemExit("no baseline.json — run `record` first")
    baseline = json.loads(BASELINE_JSON.read_text(encoding="utf-8"))
    report: dict = {"checked_at": time.strftime("%Y-%m-%d %H:%M:%S"), "git": git_state(), "gates": {}}
    exit_code = 0

    if not skip_tests:
        state = run_pytest()
        known = set(baseline["pytest"]["failures"])
        new_failures = sorted(set(state["failures"]) - known)
        report["gates"]["pytest"] = {
            "failures": state["failures"],
            "new_failures": new_failures,
            "summary_line": state["summary_line"],
            "pass": not new_failures,
        }
        status = "PASS" if not new_failures else f"FAIL (new: {new_failures})"
        print(f"[pytest] {status}")
        print(f"  {state['summary_line']}")
        if new_failures:
            exit_code = 1

    if not skip_bench:
        if reuse_smoke:
            case_dir = SMOKE_OUT_ROOT / "k12_transfer_step_mmlu24"
            if not (case_dir / "summary.csv").is_file():
                raise SystemExit(f"no previous smoke output at {case_dir}; run without --reuse-smoke")
        else:
            case_dir = run_benchmark(SMOKE_OUT_ROOT)
        current = parse_case(case_dir)
        ref = baseline["k12_transfer_step"]
        ref_tpot = float(ref["summary"]["tpot_ms_mean"])
        cur_tpot = float(current["summary"]["tpot_ms_mean"])
        delta = (cur_tpot - ref_tpot) / ref_tpot
        digest_match_ratio = (
            sum(1 for (_, a), (_, b) in zip(current["digests"], ref["digests"]) if a == b)
            / max(len(ref["digests"]), 1)
        )
        ok = float(current["summary"]["ok_count"])
        samples = float(current["summary"]["sample_count"])
        val = current["validation"]
        expected = val["expected_tokens"]
        outputs_normal = (
            val["validation_errors"] == 0
            and val["fixed_length_ok"] == int(samples)
            and (expected is None or all(t == expected for t in val["generated_tokens"]))
        )
        gate_pass = (delta <= tolerance) and ok == samples and outputs_normal
        report["gates"]["benchmark"] = {
            "ref_tpot_ms_mean": ref_tpot,
            "cur_tpot_ms_mean": cur_tpot,
            "tpot_delta_pct": round(delta * 100, 3),
            "tolerance_pct": round(tolerance * 100, 2),
            "digest_match_ratio": round(digest_match_ratio, 3),
            "validation_errors": val["validation_errors"],
            "fixed_length_ok": val["fixed_length_ok"],
            "ok_count": ok,
            "sample_count": samples,
            "pass": gate_pass,
        }
        print(f"[bench]   {'PASS' if gate_pass else 'FAIL'}  tpot {ref_tpot:.3f} -> {cur_tpot:.3f} ms "
              f"({delta * 100:+.2f}%, one-sided tol +{tolerance * 100:.0f}%), outputs_normal={outputs_normal} "
              f"(digest match {digest_match_ratio:.0%}, informational), ok={int(ok)}/{int(samples)}")
        if not gate_pass:
            exit_code = 1

    report_path = BASELINE_DIR / f"smoke_report_{time.strftime('%Y%m%d_%H%M%S')}.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"report -> {report_path}")
    return exit_code


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", nargs="?", default="check", choices=["record", "check"])
    parser.add_argument("--tolerance", type=float, default=0.03, help="one-sided tpot_ms_mean regression tolerance (default 0.03)")
    parser.add_argument("--skip-tests", action="store_true")
    parser.add_argument("--skip-bench", action="store_true")
    parser.add_argument("--reuse-smoke", action="store_true", help="re-evaluate the latest _smoke output instead of rerunning")
    args = parser.parse_args()
    if args.mode == "record":
        record()
    else:
        sys.exit(check(args.tolerance, args.skip_tests, args.skip_bench, args.reuse_smoke))


if __name__ == "__main__":
    main()
