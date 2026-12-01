# CACHED E1/E5 workflow

## Mainline audit, provenance, and boundary

The pre-implementation audit classified this feature as **partially present**.
The unified mainline already contained the modular evaluation TPOT benchmark,
the `k12_transfer_step` A5 preset, the failure-isolated three-workload suite,
the `cached` experiment profile, the tracked acceptance predictor and slot
profile, and a valid ignored reroute profile. Those implementations remain the
authoritative execution path.

The missing E1/E5 infrastructure originated in
`exp/cached-eval-v2@45d0eae` and is retained at the requested source tip
`c4790f5`. This integration restores only the missing pieces:

- a reusable clean-resource guard with automatic physical-GPU selection;
- the cumulative A0--A5 E5 ablation ladder;
- an explicit A5/E1 entry covering MMLU-Pro, MT-Bench, and HumanEval;
- a strict E1/E5 CSV collector, including the source documentation's
  previously unimplemented `--label-map`; and
- dry-run, smoke, PID/log, and atomic completion-status support.

The source scripts' hard-coded old repository, Python environment, GPU 2,
CPU 64--96, artifact locations, and MMLU JSONL are replaced with configurable
arguments and unified-mainline paths. The source guard's explicit-GPU option
name error is corrected, and it now checks both average and hottest-core CPU
load. The existing suite's tested parquet-to-JSONL converter is reused instead
of adding a second converter.

Full CACHED experiment semantics are supported only for Qwen3-30B-A3B. The
resource guard and CSV collector are model-independent utilities. This feature
does not add DeepSeek acceptance-predictor training or change either model's
production defaults.

## Ladder and configuration

Every benchmark is created with `LLM(..., config="cached")`; direct TPOT
benchmark and suite commands can select a file-driven profile with
`--engine-config`. The `cached` experiment profile is opt-in, is restricted to
`qwen3_moe`, and leaves profiling controls disabled. The ladder also passes
`engine_profile=false`, `engine_profile_cuda_sync=false`,
`verify_cost_model_profile=false`, and `transfer_aware_profile=false`.

The cumulative rungs are:

| Rung | Added mechanism |
|---|---|
| A0 | exact heterogeneous CPU/GPU offload, no speculation |
| A1 | cache-only draft with round-robin routing, fixed K=12 |
| A2 | entropy/cache-biased draft rerouting |
| A3 | predictive prefetch/updater, boundary budget 4 |
| A4 | transfer-aware adaptive K plus acceptance predictor |
| A5 | complete `k12_transfer_step` CACHED preset |

Relevant entry points are:

```bash
# Validate all generated commands without loading the model or claiming resources.
python scripts/run_ablation_ladder.py --dry-run

# Full E5 ladder. Full runs detach by default.
python scripts/run_ablation_ladder.py \
  --gpu auto --cpus 64-96 --output-root results/cached/e1_e5

# Explicit E1/A5 run on all three workloads. It also detaches by default.
python scripts/run_cached_a5.py \
  --gpu auto --cpus 64-96 --output-root results/cached/a5_main

# Stable aggregation; an explicit map can rename or relocate run directories.
python scripts/collect_eval_runs.py \
  --run results/cached/e1_e5 \
  --datasets mmlu_pro \
  --label-map A0=A0_offload_r0,A5=A5_cached_r0 \
  --output results/cached/e1_e5/collected.csv
```

`--gpu auto` chooses any clean single GPU. `--cpus` must identify enough clean,
non-overlapping cores for `--kt-num-threads`. The guard runs before every
rung/workload pair, rejects attached compute processes, excessive GPU memory or
utilization, excessive average CPU load, and a single overly busy core. This
permits parallel experiments when their physical GPUs and CPU sets are
disjoint. Full runs start a new session and persist `runner.log`, `runner.pid`,
and atomically replaced `runner.status.json`; `--foreground` is available for
interactive work. Smoke runs are foreground by default but accept `--detach`.

The reroute, verify-cost, predictor, slot-profile, model, dataset, Python, port,
and resource paths are all CLI-configurable. The valid reroute profile used for
acceptance is
`results/reroute_impl_20260531/offline_profile_20260531_203257.safetensors`;
the tracked predictor and slot profile live under `artifacts/`. The valid
verify-cost v3 input was copied byte-for-byte from the source worktree into the
ignored unified default at
`results/transfer_v3_artifact_20260719/verify_cost_v3.json`; both copies have
SHA-256 `0a668499eca2961a65d9012df5d8bf3b57059c2eb7e263c0131efcdf5d344ce1`.

## Correctness validation

The final CPU-only toolchain run was isolated to CPUs 0--31 and hid CUDA:

```bash
CUDA_VISIBLE_DEVICES='' taskset -c 0-31 \
  /home/linke/miniconda3/envs/nano_moe_refactor/bin/python -m pytest -q \
  tests/test_cached_e1_e5_workflow.py \
  tests/test_bench_eval_workload_tpot.py \
  tests/test_eval_tpot_config.py \
  tests/test_run_eval_workload_tpot_suite.py \
  --junitxml=results/cached_e1_e5_20260901/toolchain.xml
```

Actual result on 2026-09-01: `54 passed in 2.05s`. Coverage includes CPU-list
validation, process-free automatic GPU selection, average/hottest-core load,
all six rung command mappings, unified config and verify-cost forwarding,
dry-run resource isolation, default detachment, preservation of wrapper-added
A5 arguments in the detached child, PID/log/status persistence, reuse of MMLU
parquet conversion, label-map behavior, and exact aggregated fixture metrics.

Two complete dry-runs also succeeded without creating output directories: all
six MMLU-Pro rungs, and the explicit A5 entry for MMLU-Pro, MT-Bench, and
HumanEval. Every generated command parsed through the current benchmark CLI,
used `--engine-config cached`, and referenced configurable unified artifacts.

The real disconnect-safe smoke command was:

```bash
/home/linke/miniconda3/envs/nano_moe_refactor/bin/python \
  scripts/run_ablation_ladder.py --smoke --detach \
  --only A0_offload --datasets mmlu_pro \
  --output-root results/cached/e1_e5_smoke_20260831 \
  --gpu auto --cpus 32-63 --guard-sample-sec 1 --wait-max-min 10
```

The child ran as PID 1176334 with parent PID 1 and its own session. The guard
selected clean physical GPU0 at 1 MiB/0% and CPUs 32--63 at 0.1% average load
(hottest core 1.0%). MMLU-Pro validation parquet was converted by a local
pyarrow-capable environment. A0 generated 8/8 requested tokens, passed output
validation for 1/1 request, and completed with TPOT `40.011625 ms/token`.
`runner.status.json` records `completed` and return code 0. The collector wrote
one correctly labelled row. Valid ignored outputs are:

- `results/cached_e1_e5_20260901/toolchain.xml`;
- `results/transfer_v3_artifact_20260719/verify_cost_v3.json`;
- `results/cached/e1_e5_smoke_20260831/runner.{log,pid,status.json}`;
- `results/cached/e1_e5_smoke_20260831/inputs/`;
- `results/cached/e1_e5_smoke_20260831/A0_offload_r0/`; and
- `results/cached/e1_e5_smoke_20260831/collected.csv`.

The one-sample smoke TPOT is functional evidence only. E1/E5 is an experiment
workflow, is excluded from production-default selection, and makes no
performance-improvement claim.

## Invalid-result cleanup record

The first detached smoke reached model startup but passed the source parquet
directly to an environment without pyarrow/pandas support. It failed before
producing a benchmark result. After the workflow was changed to reuse the
mainline suite converter, its `runner.log`, `runner.pid`, and
`runner.status.json` were deleted; the successful run above then regenerated
the path from clean inputs. No failed-source file remains.

An initial 52-test JUnit was correct for an earlier source state but became
superseded when parquet-conversion and detached-wrapper regression tests were
added. `results/cached_e1_e5_20260831/toolchain_initial.xml` was deleted after
the final 54-test result was generated. Only this process record remains for
the invalid/superseded sources.
