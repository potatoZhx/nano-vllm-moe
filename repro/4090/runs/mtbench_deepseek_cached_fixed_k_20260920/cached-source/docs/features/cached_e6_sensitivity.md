# CACHED E6 sensitivity workflow

## Mainline audit, provenance, and boundary

The pre-implementation audit classified E6 as **absent at workflow level,
with reusable primitives present**. The unified mainline already had generic
cache-ratio and draft-K benchmark grids and commit 12's file-driven CACHED
profile, clean-resource guard, artifact plumbing, MMLU parquet conversion,
disconnect-safe execution contract, and speculative metric helpers. This
feature reuses those implementations.

The E6 definitions originate in `exp/cached-eval-v2@45d0eae` and are retained
at the requested source tip `c4790f5`. The source runner hard-coded the old
repository, environment, artifacts, GPU/CPU pair, and prepared JSONL; checked
resources only once; stopped at the first failed point; omitted the dynamic
point from dry-run; and had no machine-readable OOM/failure record. The unified
workflow adds only the missing two-axis orchestration, same-resource dynamic
reference, point manifest, failure classification, and collection.

Full CACHED semantics remain Qwen3-30B-A3B-only. This is an experiment tool,
does not train or enable a DeepSeek acceptance predictor, does not alter a
production/model profile, and does not participate in production-default
performance selection.

## Experiment definition and execution contract

The default cache axis is fixed K=12 at ratios
`0.125,0.1875,0.25,0.3125,0.375,0.4375`. Its verify-cost model is disabled
because the v3 artifact's protocol identity is tied to ratio 0.3125. The
default K axis is fixed K=`2,4,6,8,10,12` at cache ratio 0.3125, followed by an
A5 `k12_transfer_step` dynamic-K reference. Fixed points use
`draft_stop_policy=none`; the dynamic point uses the preset's transfer-aware
TPOT rule and the valid v3 artifact. Every command uses `--engine-config
cached`, predictive prefetch, profile-weighted slots, seed 20260719, and output
validation.

```bash
# Complete command validation without resources or output directories.
python scripts/run_sensitivity.py --axis cache --dry-run
python scripts/run_sensitivity.py --axis k --dry-run

# Full runs detach by default. Use disjoint port ranges for parallel sweeps.
python scripts/run_sensitivity.py --axis cache \
  --gpu 0 --cpus 32-63 --dist-port-base 38310
python scripts/run_sensitivity.py --axis k \
  --gpu 1 --cpus 64-95 --dist-port-base 38410

# Rebuild a stable CSV, including failed/OOM rows.
python scripts/collect_sensitivity.py \
  --run results/cached/e6_k
```

`--values` selects a subset and `--no-dynamic-reference` omits the K-axis A5
reference. `--with-dynamic` remains a compatibility alias. `--dataset` supports
the three E1 workloads; `--num-samples`, `--output-tokens`, model/artifact
paths, Python, seed, GPU, CPUs, and port base are configurable. Full runs start
a new session and persist `runner.log`, `runner.pid`, and atomic
`runner.status.json`; smoke runs are foreground unless `--detach` is explicit.

The guard runs before every point. With `--gpu auto`, the first point selects a
clean physical GPU and later fixed/dynamic points recheck and retain that same
GPU, keeping the K comparison on one device. Explicit parallel sweeps must use
disjoint GPUs, CPU sets, and distributed port ranges. A failed point is
classified as `oom` for common PyTorch/CUDA allocation signatures or `failed`
otherwise; the default continues to later points, while `--stop-on-failure`
restores fail-fast sweep behavior.

`sensitivity.manifest.json` atomically records command, resource request,
chosen GPU, timestamps, duration, output/log paths, return code, and one of
`pending`, `running`, `completed`, `oom`, or `failed` for every requested
point. `collected.csv` always retains OOM/failed/incomplete rows with blank
metrics and their error text. A point marked completed must have a readable
dataset summary; the collector never silently accepts a missing result.

## Correctness validation

The final CPU-only toolchain run used CPUs 0--31 with CUDA hidden:

```bash
CUDA_VISIBLE_DEVICES='' taskset -c 0-31 \
  /home/linke/miniconda3/envs/nano_moe_refactor/bin/python -m pytest -q \
  tests/test_cached_e6_sensitivity.py \
  tests/test_cached_e1_e5_workflow.py \
  tests/test_bench_eval_workload_tpot.py \
  tests/test_eval_tpot_config.py \
  --junitxml=results/cached_e6_20260901/toolchain.xml
```

Actual result on 2026-09-01: `62 passed in 2.00s`. Coverage verifies both
default axes, value validation, fixed/dynamic protocol flags, unified CLI
parsing, dry-run isolation, default detachment, OOM detection, continuation
after failure, first-point GPU selection plus later same-GPU rechecks, atomic
status/manifest content, completed/OOM/pending CSV rows, exact aggregate
metrics, and rejection of falsely completed points without results.

Both complete default matrices also passed dry-run. The cache dry-run emitted
all six fixed-K points. The K dry-run emitted all six fixed points plus the A5
dynamic reference; every generated command parsed through the current
benchmark CLI, and neither dry-run claimed a GPU or created its output root.

## Real two-axis smoke

Two disconnect-safe runners executed concurrently with disjoint resources and
distributed ports:

```bash
python scripts/run_sensitivity.py --axis cache --values 0.1875 \
  --smoke --detach --gpu 0 --cpus 32-63 --dist-port-base 38310 \
  --guard-sample-sec 1 --wait-max-min 10 \
  --output-root results/cached/e6_cache_smoke_20260901

python scripts/run_sensitivity.py --axis k --values 4 \
  --smoke --detach --gpu 1 --cpus 64-95 --dist-port-base 38410 \
  --guard-sample-sec 1 --wait-max-min 10 \
  --output-root results/cached/e6_k_smoke_20260901
```

Before launch, both GPUs used 1 MiB at 0%; CPU32--63 and CPU64--95 each
averaged 0.0% busy. Each point repeated the guard. The cache runner was PID
1461008; the K runner was PID 1461011. Both had parent PID 1 and independent
sessions. Actual collected results were:

| Axis/point | GPU / CPUs / port | Status | TPOT (ms/token) | Rounds | Drafted mean | MAL | Acceptance | MB/token |
|---|---|---|---:|---:|---:|---:|---:|---:|
| cache 0.1875, fixed K=12 | 0 / 32--63 / 38310 | completed | 40.274861 | 1 | 6.000 | 6.000 | 1.0000 | 119.987 |
| K=4, cache 0.3125 | 1 / 64--95 / 38410 | completed | 42.251600 | 2 | 2.500 | 2.500 | 1.0000 | 126.728 |
| dynamic A5, cache 0.3125 | 1 / 64--95 / 38411 | completed | 27.900860 | 1 | 6.000 | 6.000 | 1.0000 | 117.291 |

Every point returned 0, generated 8/8 requested tokens for 1/1 request, and
had row status `ok` with an empty output-validation error. Logs contain no
traceback, CUDA error/OOM, assertion, mapping mismatch, validation failure, or
port conflict. Both runner statuses are `completed` with zero failed points.

Valid ignored outputs are:

- `results/cached_e6_20260901/toolchain.xml`;
- `results/cached/e6_cache_smoke_20260901/`; and
- `results/cached/e6_k_smoke_20260901/`.

The one-sample, eight-token TPOT values validate execution and collection only;
they are not paper results or performance-improvement claims. Per the plan, no
full E6 paper matrix was refreshed.

## Invalid-result cleanup record

No invalid or superseded E6 source remains under `results/`:

- the first parallel attempt reused distributed port 38310 across two GPUs;
  K=4 correctly recorded `EADDRINUSE` while the cache and dynamic points ran.
  Because the batch was not isolated and was then superseded by resource-
  provenance changes, both complete result directories were deleted;
- the second attempt exposed an initialization-placement error in the new
  same-GPU pinning variable before either model started. Both failed smoke
  directories were deleted after the unit and runner fix; and
- two failing JUnits and two otherwise passing but source-stale JUnits were
  deleted as their issues were fixed or coverage changed. The final JUnit cited
  above was regenerated from the committed source state.

The causes, corrections, and dispositions remain only in this document and the
whole-process execution log.
