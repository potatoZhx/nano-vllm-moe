# CACHED E7 overhead analysis

## Mainline audit, provenance, and boundary

The pre-implementation audit classified E7 as **partial**. The unified
mainline already records and exports acceptance-readback time/count,
verify-cost proxy compute time/count, predictor-head compute time, draft and
verify visible prefetch overhead, verify-prefetch bookkeeping, publication and
metadata-offload busy time, and metadata bytes. It also already contains the
complete `benchmarks/micro/bench_verify_boundary_overhead.py` runner and its
CPU-work-matched prefetch-on/off comparison builder. None of that engine or
benchmark code is duplicated by this feature.

The missing offline analyzer originated in
`exp/cached-eval-v2@45d0eae` and was retained at the requested source tip
`c4790f5`. That version treated the model's predicted verify latency as if it
were estimator execution time, changed absent counters to numeric zero,
selected one profile directory by convention, and had no input path for the
boundary benchmark. The unified implementation restores only the missing
aggregation and boundary-summary connection while reusing commit 14's strict
profile discovery and missing-value helpers.

This is an offline experimental tool. It adds no engine option, changes no
model default, is disabled unless the script is invoked, and does not
participate in production-default performance selection. Complete CACHED
experiment semantics remain Qwen-only. The generic CSV/JSON reader can consume
another model's compatible profile, but doing so is not a DeepSeek CACHED
claim and does not train a DeepSeek acceptance predictor.

## Interface and measurement semantics

Aggregate online counters with:

```bash
taskset -c 0-31 python scripts/analyze_overhead.py \
  --run results/cached/a5_main \
  --datasets mt_bench,humaneval,mmlu_pro \
  --dataset-map \
mt_bench=A5_cached_mt_bench_r0,humaneval=A5_cached_humaneval_r0,mmlu_pro=A5_cached_r0 \
  --output results/cached/e7_analysis/e7_overhead.csv \
  --boundary-summary results/cached/e7_boundary/summary.json
```

`--dataset-map` and `--allow-missing-datasets` have the same strict semantics
as E2--E4: ambiguous run discovery, malformed/empty profiles, and missing
requested datasets fail unless the missing dataset was explicitly allowed.

The command emits:

- `e7_overhead.csv`: actual acceptance readback and verify-cost proxy compute
  totals/counts/per-call values, predictor-head total, draft/verify visible
  prefetch and verify-bookkeeping time per measured trace round, separately
  labelled background update busy time, metadata volume, and a coverage count
  for every optional metric family;
- `e7_boundary.csv`: all 25 fields produced by the current boundary
  benchmark's CPU-work-matched comparison rows, including K, verify latency,
  visible boundary cost, route/token work, hit/acceptance context, and graph
  coverage;
- `e7_boundary_failures.csv`: every failed boundary case and error from the
  benchmark summary; and
- `e7_analysis_manifest.json`: exact input profiles, dataset disposition,
  output paths, boundary-summary path/SHA-256/metadata, and counter policy.

A missing counter stays blank and its coverage is zero. A recorded zero stays
numeric. In particular, `spec_step_traces[*].verify_cost_last_prediction_ms`
is a predicted workload latency and is never used as estimator runtime.
Estimator overhead comes only from the online
`acceptance_readback_{ms,count}` and
`verify_cost_proxy_{total_ms,prediction_count}` timers; predictor-head compute
is reported separately. Visible critical-path overhead and metadata/publication
busy time can overlap and therefore are not added into a synthetic TPOT.

The boundary input must be the current benchmark's `summary.json` shape.
Incomplete comparison rows are rejected, failures remain visible, and the
source file is hashed. Omitting `--boundary-summary` is valid and produces
header-only boundary CSVs plus manifest status `not_provided`; it is not
misrepresented as a zero-overhead measurement.

## Correctness validation

The final CPU-only regression run used CPUs 0--31 and hid CUDA:

```bash
CUDA_VISIBLE_DEVICES='' taskset -c 0-31 \
  /home/linke/miniconda3/envs/nano_moe_refactor/bin/python -m pytest -q \
  tests/test_cached_e7_overhead.py \
  tests/test_cached_e2_e4_analysis.py \
  tests/test_cached_e1_e5_workflow.py \
  tests/test_cached_e6_sensitivity.py \
  tests/test_latency_breakdown.py \
  --junitxml=results/cached_e7_20260901/toolchain.xml
```

Actual result on 2026-09-01: `45 passed in 1.92s`. E7 tests check exact timer/count
arithmetic, metric coverage, missing-versus-recorded-zero output, strict
boundary fields/failures, manifest hashing, header-only no-boundary output,
and full file generation. One regression invokes the current boundary
benchmark's `_comparison_rows` implementation and passes its actual output
through the E7 loader, so the integration is not validated only against a
handwritten fixture. The benchmark CLI also loaded successfully with:

```bash
/home/linke/miniconda3/envs/nano_moe_refactor/bin/python \
  benchmarks/micro/bench_verify_boundary_overhead.py --help
```

The valid ignored JUnit is
`results/cached_e7_20260901/toolchain.xml`.

## Real profile smoke

The offline smoke reused the valid dynamic A5 profile produced by commit 13;
it did not launch or interfere with a GPU experiment:

```bash
CUDA_VISIBLE_DEVICES='' taskset -c 0-31 \
  /home/linke/miniconda3/envs/nano_moe_refactor/bin/python \
  scripts/analyze_overhead.py \
  --run results/cached/e6_k_smoke_20260901/dynamic_r0 \
  --output results/cached/e7_smoke_20260901/e7_overhead.csv \
  --datasets mmlu_pro
```

The command returned 0 and analyzed one profile/one trace round. Actual
available values were draft visible `66.253027 ms/round`, verify visible
`3.162695 ms/round`, verify bookkeeping `0.133692 ms/round`, background update
busy `134.918269 ms/round`, and metadata offload `0.844800 MB/round`.
Acceptance-readback and verify-cost proxy execution counters were not enabled
in that earlier profile and therefore appeared as blanks with coverage zero,
not fabricated zeros. Because no boundary run was supplied, both boundary
CSVs contain headers only and the manifest records `not_provided`.

Valid ignored outputs are under
`results/cached/e7_smoke_20260901/`. These are functional aggregation values,
not a performance comparison or production-default claim.

## Invalid-result cleanup record

The first combined test invocation added the unrelated baseline
`tests/test_dual_queue_bench.py`. Its four setup errors are the repository's
existing reference to the absent `scripts/bench_dual_queue_prefetch.py`, not a
failure of the already-retained verify-boundary runner or E7 integration. The
failed `toolchain_initial.xml` was deleted after the relevant E7 suite was
corrected and rerun. No erroneous, failed, empty, or superseded E7 result
source remains under `results/`; only this process record is versioned.
