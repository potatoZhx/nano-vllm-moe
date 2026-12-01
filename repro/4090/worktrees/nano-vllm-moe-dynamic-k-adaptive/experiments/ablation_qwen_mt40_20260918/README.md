# Qwen cumulative ablation on MT-Bench 40

Requested ladder (one measured run per rung):

| Rung | Graph execution | Draft policy | Cache updater | Draft length |
| --- | --- | --- | --- | --- |
| A0 Offload | eager | none | off | none |
| A1 + CUDA Graph | exact heterogeneous decode graph | none | off | none |
| A2 + Cache-only draft | draft/verify graphs | drop_miss | off | fixed K4 |
| A3 + Rerouting | draft/verify graphs | entropy_cache_bias | off | fixed K4 |
| A4 + Updater | draft/verify graphs | entropy_cache_bias | current direct-active updater | fixed K4 |
| A5 + Dynamic K | draft/verify graphs | entropy_cache_bias | current direct-active updater | K1–9 |

All rungs start from the current Qwen `auto` profile. The standalone runner
avoids the legacy benchmark CLI defaults overriding that profile. CPU expert
execution is explicitly enabled in every rung. All stages retain 2,016 active
expert slots (profile-weighted, average 42/layer), pinned readback, mapped KT
graph output and the same CPU backend. Offload performs the original target
routes with GPU-resident experts and CPU misses.

The workload is the first 40 MT-Bench records in file order, using the existing
benchmark's first-turn prompt formatter. Each produces 512 tokens with greedy
decoding and EOS ignored, one sequence at a time. Fixed-K stages use K4 without
a tuning sweep. There is one independent process per stage, seed 42+i for
request i, physical GPU2, CPU affinity 64–96 and 16 KT threads.

KV capacity is capped at a common 25 blocks (256 tokens/block), as in the
existing direct-active measurement harness, to prevent graph/prefetch memory
differences from changing the available KV budget. This exceeds every selected
prompt plus its output and speculative suffix. Context limit is 4,096. An
insufficient available KV allocation is an error, never silently increased.

Startup calibration, graph capture and a separate 32-token warmup are excluded
from timing. During that warmup, temporary dispatch wrappers prove that the
intended eager/standard/draft/verify paths are actually exercised. The wrappers
are removed before measurement. No engine timing profiler or synchronizing
profiler is enabled during the measured requests. Raw existing speculative
traces and output tokens are saved after each request.

## Running

```bash
/home/linke/miniconda3/envs/nano_moe_refactor/bin/python -u \
  experiments/ablation_qwen_mt40_20260918/run.py \
  --output results/qwen_ablation_mt40_20260918 \
  --gpu 2 --cpus 64-96 --samples 40 --output-tokens 512
```

`--prepare-only` validates all configurations and writes the frozen plan
without loading model weights. The suite checks resources before each rung,
runs rungs serially on the same GPU, and checks progress every 30 minutes while
a worker is running. Worker exits are handled immediately. A worker with no
progress for over 30 minutes is terminated and reported as failed. The suite
does not terminate other users' work. Complete rungs can be resumed; incomplete
attempt directories must first be preserved under another name.

The plan records complete pre-runtime configurations, selected prompts and
token IDs, source/data hashes, commit and dirty-worktree information. Workers
refuse to start if production sources, configuration, or inputs changed.
`resolved_config.json` records the configuration after actual initialization.

## Results and interpretation

The result root contains `status.json`, `runner.log`, one process log per rung,
and `summary.json` / `summary.csv`. Each rung also contains 40 request JSONs,
40 trace JSONs, its warmup graph evidence, calibration, resident slot layout,
effective configuration and completion status. On completion the runner writes
`ablation.png`, `ablation.pdf` and `ablation.svg`.

Headline TPOT is `1000 * sum(decode_sec) / sum(output_tokens - 1)`; it excludes
prefill, startup, and warmup. MAL is accepted draft tokens / speculative rounds,
and acceptance rate is accepted draft tokens / drafted tokens. Tail-clipped
rounds, including K0, remain in the raw K histogram and means. P50/P90 describe
variation between the 40 requests, not repeat-to-repeat uncertainty. A0/A1 do
not have speculative acceptance metrics.

A0→A1 measures graph support on exact heterogeneous decode. A5/A1 compares the
complete speculative system against an exact offloader already using graphs.
Each later delta is conditional on the preceding mechanisms, not a standalone
or additive attribution. A single run cannot establish statistical significance.

The run preserves the current Dynamic-K implementation, including the documented
`reroute_gap_work` signal limitation; it does not claim to isolate that feature.
Cross-stage greedy output equality is reported from the saved token IDs, rather
than assumed from the exact speculative acceptance algorithm. Any mismatch must
be discussed separately from successful completion and fixed output length.

## Completed measurements and report (2026-09-19)

All six workers completed 40/40 requests on 2026-09-18 (last worker: 18:25 UTC).
The original process failed only at the final matplotlib import. Preserve
`run.py` unchanged: its hash is part of the measurement provenance. The separate
CPU-only postprocessor audits saved requests/traces, generates the report and
plots, and repairs the stale suite status without rerunning any model:

```bash
/home/linke/miniconda3/envs/ktransformers/bin/python \
  experiments/ablation_qwen_mt40_20260918/report.py \
  --output results/qwen_ablation_mt40_20260918
```

See [the Chinese result report](../../results/qwen_ablation_mt40_20260918/report.md),
[original CSV](../../results/qwen_ablation_mt40_20260918/summary.csv), and
[ablation figure](../../results/qwen_ablation_mt40_20260918/ablation.png).
Raw measurements, original summary files, and the historical plotting error are
not modified. `audit.json` records request/trace accounting, pairwise token
equality and input SHA256 hashes. `output_divergence.csv` gives each request's
first differing token versus A0.

Execution/length checks pass. Per the user's clarified criterion, token identity
is not required and does not determine success; output quality is assessed
separately. Pairwise equality is retained only as a diagnostic. The report also
includes a light text-quality review and all 240 decoded outputs. Some outputs
contain repeated answer/user lines or incomplete reasoning under forced
512-token, ignore-EOS generation. These observations are not a formal MT-Bench
quality score and do not establish either quality equivalence or degradation.
