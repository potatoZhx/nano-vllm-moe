# Complete CACHED driver and plotter

## Mainline audit, provenance, and boundary

The pre-implementation audit classified this feature as **partial**. Commits
12--15 already provide the clean-resource E1/E5 and E6 runners, result
collectors, E2--E4/E7 analyzers, and the verify-boundary benchmark. Those tools
remain the owners of experiment semantics and are invoked by the new driver;
none is reimplemented.

The source `run_cached_eval_driver.sh` originated in
`exp/cached-eval-v2@45d0eae` and is retained at `c4790f5`. It hard-coded the old
repository, foreground execution, one GPU/CPU pair, and four sequential
commands. It had no phase selection, durable status, resume validation,
analysis, E7 boundary import, or plotting. The E1 and E2--E6 plotting scripts
were outside the engine repository in `cached-eval-v2-pack`, assumed old paths
and CSV columns, and wrote generated figures beside their source. The unified
implementation restores their plotting intent with explicit current-schema
inputs and keeps all PNG/PDF output under ignored `results/`. Historical
figures and old raw results were not copied into Git.

This workflow has complete CACHED semantics for Qwen. It changes no model or
engine default, adds no always-on runtime behavior, does not train a DeepSeek
predictor, and does not participate in production-default performance
selection. Generic collectors and plots can display a compatible DeepSeek
profile, but that is not a DeepSeek CACHED experiment claim.

## One-click driver

`scripts/run_cached_eval_driver.py` exposes these ordered phases:

1. `e1_e5`: MMLU-Pro A0--A5 cumulative ladder;
2. `a5_workloads`: A5 on MT-Bench and HumanEval;
3. `e6_cache`: full cache-ratio axis;
4. `e6_k`: fixed K axis and same-resource dynamic reference;
5. `boundary`: CPU-work-matched verify-prefetch on/off benchmark;
6. `analyze`: E1/E5 collection plus E2--E4 and E7 aggregation; and
7. `plot`: local E1--E7 PNG/PDF rendering from available inputs.

Run a complete command-only validation without creating an output directory or
claiming resources:

```bash
/home/linke/miniconda3/envs/nano_moe_refactor/bin/python \
  scripts/run_cached_eval_driver.py \
  --dry-run --phases all \
  --output-root results/cached/driver_dry_run \
  --plot-python /home/linke/miniconda3/envs/ktransformers/bin/python
```

The 2026-09-01 full dry-run returned 0, printed all seven phases and every
effective child command, used nonoverlapping distributed-port ranges, included
the boundary-to-E7 summary path, and left no
`results/cached/driver_dry_run_20260901` directory.

A full run detaches by default:

```bash
/home/linke/miniconda3/envs/nano_moe_refactor/bin/python \
  scripts/run_cached_eval_driver.py \
  --phases all \
  --output-root results/cached/driver_full \
  --gpu auto --cpus 64-95 --analysis-cpus 0-31 \
  --plot-python /home/linke/miniconda3/envs/ktransformers/bin/python
```

`--phases` accepts any comma-separated subset and restores canonical order.
`--smoke` reduces E1/E5 to A0+A5, cache to the configured smoke ratio, K to one
fixed point plus an optional dynamic reference, and boundary to one matched
case. Full runs are disconnect-safe automatically; smoke is foreground unless
`--detach` is explicit. The output root contains `driver.pid`, `driver.log`,
atomic `driver.status.json`, `driver.manifest.json`, per-phase logs, raw runs,
analysis, and figures.

Every GPU case still passes the stage runner's resource guard. Boundary runs
are guarded directly by the driver. Each process gets one selected physical
GPU and the requested CPU set; analysis/plot commands hide CUDA and use the
separate `--analysis-cpus` set. This follows the project policy that independent
single-GPU experiments may run in parallel only on clean, disjoint resources.

E6 can validly contain unsupported/OOM points on a 24 GB card. A nonzero E6
child return is tolerated only when its manifest has no pending/running point,
at least one point completed, every other point is explicitly `oom` or
`failed`, and `collected.csv` is parseable. The driver records
`completed_with_failures` and continues. Any other nonzero child, incomplete
manifest, missing artifact, or failed phase-output validation stops the driver.

## Resume contract

Resume is explicit:

```bash
python scripts/run_cached_eval_driver.py \
  --resume --phases e6_cache,e6_k,analyze,plot \
  --output-root results/cached/driver_full
```

The driver refuses a nonempty root without `--resume`, and `--resume` itself
requires an existing, valid `driver.manifest.json`. A completed phase is
skipped only when its phase-specific outputs remain parseable. E1/E5 requires
the matching dataset row and a nonempty saved profile for every case. E6 loads
the required existing manifest, validates axis/dataset/root/exact point plan,
retains
completed points with a parseable summary and profile, pins remaining automatic
points to the already-used GPU, and retries only noncompleted points. Boundary
uses its existing per-case resume and must finish with a nonempty comparison
and no failures. Analysis manifests and every plotted PNG/PDF pair are checked.

Invalid outputs therefore cause the owning phase to rerun instead of being
silently trusted. Point/case retry logs are replaced, while the versioned
feature/process documents retain the reason and cleanup history.

## Repository-local plotter

`scripts/plot_cached_results.py` imports matplotlib lazily and accepts only
explicit CSV/directory inputs. Install the optional dependency set when the
engine environment does not already provide plotting packages:

```bash
pip install -e '.[experiments]'
```

Example:

```bash
python scripts/plot_cached_results.py \
  --e1-csv results/cached/analysis/e1_comparison.csv \
  --mechanism-dir results/cached/analysis/mechanism \
  --ablation-csv results/cached/analysis/e1_e5_collected.csv \
  --cache-csv results/cached/e6_cache/collected.csv \
  --k-csv results/cached/e6_k/collected.csv \
  --overhead-csv results/cached/analysis/e7/e7_overhead.csv \
  --boundary-csv results/cached/analysis/e7/e7_boundary.csv \
  --output-dir results/cached/figures --only auto --allow-missing
```

Available figures are `e1`, `spec`, `cache`, `ablation`, `breakdown`,
`sensitivity`, `overhead`, and `boundary`. Every selected figure is emitted as
300-dpi PNG and PDF. `figure_manifest.json` hashes every input and output and
records skipped unavailable figures. Missing numeric measurements remain N/A
or absent; failed/OOM sensitivity points are excluded rather than plotted at
zero; visible and background E7 timers remain distinct.

E1 requires a provenance-managed normalized CSV with exactly
`dataset,method,tpot_ms_mean`. It rejects duplicates, incomplete
dataset-by-method matrices, missing/nonpositive values, and switches TPOT to a
log scale when method magnitudes differ by at least 4x. The driver accepts this
through `--e1-comparison-csv`; without it, E1 is skipped rather than populated
from historical paper numbers.

## Correctness validation

The final CPU-only regression command was:

```bash
CUDA_VISIBLE_DEVICES='' taskset -c 0-31 \
  /home/linke/miniconda3/envs/nano_moe_refactor/bin/python -m pytest -q \
  tests/test_cached_driver_plotter.py \
  tests/test_cached_e1_e5_workflow.py \
  tests/test_cached_e6_sensitivity.py \
  tests/test_cached_e2_e4_analysis.py \
  tests/test_cached_e7_overhead.py \
  tests/test_latency_breakdown.py \
  --junitxml=results/cached_driver_20260901/toolchain.xml
```

Actual result on 2026-09-01: `57 passed`. Coverage includes canonical phase
selection, all-stage dry-run, parsing generated child commands with the current
stage/boundary parsers, default detach, atomic manifest/status behavior,
validated phase/case/point resume without resource claims, E6 terminal failure
handling, strict plotting schemas, E1 matrix rules, missing-versus-zero
semantics, and all earlier CACHED workflow regressions.

The final standalone rendering smoke used valid outputs from commits 12--15
plus clearly labelled synthetic E1 and boundary schema fixtures under
`results/cached/plotter_fixture_20260901/`. It generated and visually inspected
all eight PNG/PDF pairs under `results/cached/plotter_smoke_20260901/`; the
manifest contains nonempty files and SHA-256 digests. Fixture values are only a
format/rendering test and are not experimental measurements.

## Disconnect-safe small-sample chain

The real end-to-end smoke was launched detached with PID `1565991`:

```bash
/home/linke/miniconda3/envs/nano_moe_refactor/bin/python \
  scripts/run_cached_eval_driver.py \
  --smoke --detach --phases e1_e5,analyze,plot \
  --output-root results/cached/driver_smoke_20260901 \
  --mmlu-pro-path \
results/cached/e1_e5_smoke_20260831/inputs/mmlu_pro_validation.jsonl \
  --plot-python /home/linke/miniconda3/envs/ktransformers/bin/python \
  --cpus 64-95 --analysis-cpus 0-31 --dist-port-base 39010
```

The initial guard selected clean GPU 0 at 1 MiB / 0% utilization and 32 idle
CPUs. It rechecked the released GPU and CPU set before A5. A0 and A5 each
generated 8 validated tokens and completed in `105.4s` and `105.1s`; their
functional-smoke TPOT was `34.584333` and `29.833016 ms/token`. The driver phase
took `215.008s`, analysis `0.109s`, and final plotting about `1.4s`. Collection
produced two rows, E2--E4/E7 produced all declared files, and five available
figures produced nonempty PNG/PDF pairs. Sensitivity and real boundary were not
selected in this small chain and were explicitly absent/skipped.

After the final files existed, the same `--resume --phases e1_e5,analyze,plot`
command skipped all three phases from validated outputs without touching the
GPU. Valid ignored evidence is under
`results/cached/driver_smoke_20260901/`.

These small-sample timings are functional evidence only and make no production
performance claim.

## Invalid-result cleanup record

The first 49-test run had one test-fixture directory-creation error; its failed
JUnit was deleted after correction. Passing intermediate JUnits were
superseded by the final expanded suite and deleted. Visual review found a
shared-axis layout warning, a one-dataset K-bar offset, a misleading dynamic-K
x coordinate, and an off-axis/miscolored missing-cache legend. Each affected
figure directory was removed or overwritten after the code fix, then fully
regenerated and re-inspected. The final regeneration was first invoked with the
engine-only environment, which lacks the optional plotting dependencies; it
failed before writing anything and was rerun successfully with the documented
plotting environment. No failed, warned, erroneous, or superseded driver/plot
result source remains under `results/`; only this process record is versioned.
