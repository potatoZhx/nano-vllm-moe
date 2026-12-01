# CACHED E2--E4 mechanism analysis

## Mainline audit, provenance, and boundary

The pre-implementation audit classified this feature as **partial**. The
unified mainline already provided per-request speculative traces, current
cache/prefetch/profile counters, the basic E1/E5 metric collector, and a
separate production TPOT latency-breakdown implementation. It did not provide
the CACHED paper's E2 acceptance/K tables, E3 cache-behavior table, or E4
per-round mechanism busy-time table. Existing collection and latency code was
retained rather than reimplemented.

The three-table analyzer originated in `exp/cached-eval-v2@45d0eae` and is
retained at the requested source tip `c4790f5`. The source version selected at
most one profile directory by convention, silently skipped zero-byte JSON,
interpreted absent graph-path cache counters as 100% hit rate, reported an
unqualified mean CPU ratio, and converted missing latency counters to zero.
The unified analyzer preserves the experiment formulas but makes input
selection and missing-field semantics explicit.

This is CPU-only post-processing. It changes no engine option or model profile,
is supported for CACHED Qwen runs, does not train a DeepSeek predictor, and is
excluded from production-default performance selection.

## Inputs, outputs, and semantics

The analyzer discovers runs through their `summary.csv` dataset value and all
`*_profiles/sample*.json` below the selected run. Multiple candidates for one
dataset are rejected instead of silently combined; `--dataset-map
DATASET=PATH` resolves the choice. Missing requested datasets are errors unless
`--allow-missing-datasets` is explicit. Empty JSON, a non-object payload,
invalid trace shape, impossible accepted/drafted counts, and observed K above
12 are errors.

```bash
taskset -c 0-31 python scripts/analyze_mechanism_runs.py \
  --run results/cached/a5_main \
  --datasets mt_bench,humaneval,mmlu_pro \
  --dataset-map \
mt_bench=A5_cached_mt_bench_r0,humaneval=A5_cached_humaneval_r0,mmlu_pro=A5_cached_r0 \
  --output results/cached/mechanism_analysis
```

The output directory contains:

- `e2_spec_progress.csv`: conditional acceptance at positions 1--8 with both
  eligible and accepted round counts;
- `e2_k_dist.csv`: exact K=1--12 round counts, fractions, and percentages;
- `e2_summary.csv`: profile/trace coverage, rounds, mean drafted length, MAL,
  and token acceptance;
- `e2_calibration.csv`: mean predicted alpha, observed conditional alpha, and
  prediction count by position;
- `e3_cache_behavior.csv`: verify cache hit, CPU-routed fraction, transfer per
  committed token, and a scope/coverage column for every metric;
- `e4_latency_breakdown.csv`: component busy milliseconds per measured round,
  denominator coverage, missing-profile count, and the explicit
  `overlapped_busy_time_not_additive` semantic; and
- `analysis_manifest.json`: exact input profiles, dataset disposition, output
  names, and missing-field policy.

E3 uses verify pre-transfer miss/active counters only when both exist and the
denominator is positive. Missing graph-path counters produce a blank hit rate
with scope `unavailable`, never a fabricated 100%. CPU route fraction prefers
verify execution route totals, falls back to the mean profile-level
`cpu_route_ratio` with that scope named, and otherwise remains blank. Transfer
metrics include only profiles containing bytes, accepted-token, and verify-call
counters and report their coverage.

E4 divides each cumulative component only by trace rounds from profiles where
that component is present. A recorded numeric zero remains `0.0000`; a missing
counter remains blank. The components describe overlapping GPU/CPU/background
busy time and cannot be summed into critical-path wall time. The retained
production latency-breakdown tool remains the appropriate source for closed
TPOT wall-time accounting.

## Correctness validation

The final isolated test run used CPUs 0--31 and hid CUDA:

```bash
CUDA_VISIBLE_DEVICES='' taskset -c 0-31 \
  /home/linke/miniconda3/envs/nano_moe_refactor/bin/python -m pytest -q \
  tests/test_cached_e2_e4_analysis.py \
  tests/test_cached_e1_e5_workflow.py \
  tests/test_cached_e6_sensitivity.py \
  tests/test_latency_breakdown.py \
  --junitxml=results/cached_e2_e4_20260901/toolchain.xml
```

Actual result on 2026-09-01: `38 passed in 1.87s`. The smoke fixture verifies
exact conditional acceptance, K counts/fractions, MAL, token acceptance,
predictor calibration, measured cache-hit and verify CPU-route ratios,
MB/token, profile coverage, and all six CSV schemas. Separate missing-field
coverage proves that an absent hit counter is blank rather than 100%, an absent
latency component is blank rather than zero, a present zero remains numeric,
ambiguous discovery requires a map, explicitly missing datasets are recorded,
and empty profile JSON fails. The retained production latency breakdown also
passes its closure, residual-attribution, aggregation, and warning tests.

## Real smoke-profile aggregation

The real offline smoke used the valid A5 dynamic profile produced by commit 13:

```bash
CUDA_VISIBLE_DEVICES='' taskset -c 0-31 \
  /home/linke/miniconda3/envs/nano_moe_refactor/bin/python \
  scripts/analyze_mechanism_runs.py \
  --run results/cached/e6_k_smoke_20260901/dynamic_r0 \
  --datasets mmlu_pro \
  --output results/cached/e2_e4_smoke_20260901
```

The command returned 0 and produced every declared CSV plus its manifest.
Actual fixture-derived values were:

- E2: one round, drafted mean/MAL `6.000/6.000`, token acceptance `1.0000`;
  positions 1--6 each had conditional acceptance `1.0000`, positions 7--8 had
  zero eligible rounds and blank alpha, and K=6 held 100% of rounds;
- predictor rows contained one prediction at positions 1--6 and explicit zero
  counts/blanks at positions 7--8;
- E3: graph-path hit counters were absent, correctly yielding blank /
  `unavailable`; profile CPU-route fraction was `0.5863`, transfer was
  `117.291 MB/token`, and each reported metric carried coverage 1; and
- E4: all ten components had one measured round and zero missing profiles.
  Draft/verify busy time was `103.3416/41.1697 ms/round`; the much larger
  `1270.3612 ms/round` CPU-expert total demonstrates why these overlapping
  worker times are explicitly non-additive.

Valid ignored outputs are
`results/cached_e2_e4_20260901/toolchain.xml` and
`results/cached/e2_e4_smoke_20260901/`. No GPU experiment or performance claim
was made.

## Invalid-result cleanup record

The initial 34-test JUnit was fully passing but became superseded when the
retained production latency-breakdown regression suite was added to final
acceptance. It was deleted before the 38-test JUnit above was generated. No
failed, erroneous, empty, or superseded E2--E4 result source remains under
`results/`; only this process record is versioned.
