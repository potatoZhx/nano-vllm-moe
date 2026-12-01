# direct-active management overhead on the compute stream

This follow-up separates foreground work from exposed compute-stream windows.
The final paper artifacts and Chinese audit are under
[`results/overhead_critical_path_20260921`](../../results/overhead_critical_path_20260921/report.md).

## Scope and protocol

- Frozen Sept19 Qwen3-30B-A3B A5 source: 160 verified source hashes, direct-active
  all, 42 active slots/layer, no prefetch staging, Dynamic K1–9, SVIP reroute
  entropy, joint-work route cost. Production files are never edited.
- GPU2 RTX 4090, CPUs 64–96, KT 16 threads, BS1, fixed 25 KV blocks.
- Eight frozen MT-Bench prompts, greedy, ignore EOS, 512 output tokens, seed
  42+i. Independent-process ABBA: control/events/events/control.
- A separate 2×128-token Nsight run validates forward-graph scheduling and
  expert DMA. Its timings are excluded from the primary table.
- Common CUDA drain before and after each measured request, outside timed
  decode. No additional full-device synchronization inside decoding.

`trace_runtime.py` records both foreground timestamps and stream events. The
five policy regions preserve the original AST when probes are removed. The
remaining wrappers measure request state, incremental sampler entropy,
estimator input copy/tail/readback, prefetch submission, cache management,
metadata foreground work/lock waits, and consumer weight-ready dependencies.
Events are allocated before measurement; elapsed time is read after the
request-boundary drain. Three real GPU queue probes validate visible host
delay, hidden host delay and consumer stream waiting.

`accounting.py` removes nested ownership. A weight wait inside publication is
counted once. A transfer-stream window is auxiliary resource activity, while
its host enqueue remains owned by the foreground submitter. Empty event
windows establish the resolution scale; the primary table retains raw probe
costs. Exposed windows are not a causal estimate of removable TPOT, and
overlap does not establish absence of resource contention.

## Running and auditing

Use the `nano_moe_refactor` environment for model runs and CPU policy checks.
`suite.py` requires a fresh output directory (its `OUT` constant) and refuses
to run without a clean GPU/CPU resource guard. Every request saves protocol,
output, speculative trace, scope intervals and configuration evidence.

```bash
/home/linke/miniconda3/envs/nano_moe_refactor/bin/python experiments/overhead_critical_path_20260921/suite.py
CUDA_VISIBLE_DEVICES='' /home/linke/miniconda3/envs/nano_moe_refactor/bin/python experiments/overhead_critical_path_20260921/validate_policy.py
python -m unittest discover -s experiments/overhead_critical_path_20260921 -p 'test_*.py'
/home/linke/miniconda3/envs/ktransformers/bin/python experiments/overhead_critical_path_20260921/analyze.py
/home/linke/miniconda3/envs/ktransformers/bin/python experiments/overhead_critical_path_20260921/analyze_nsys.py
python experiments/overhead_critical_path_20260921/write_report.py
```

The plotting environment contains Matplotlib; the runtime environment does
not. PDF previews use the same numbers as the LaTeX table, but are not TeX
compilations. The table uses `booktabs`.

## Retained prototypes

`pilot_events/` and `formal/` verified the method before the scope audit found
the separate incremental entropy program and estimator input copy. Their
numbers are excluded from the final analysis. `pre_entropy_probe/` preserves
the exact earlier measurement scripts. `complete_guard_attempt*/` contains
resource-guard failures while an earlier worker was releasing the GPU; no
model measurement took place in those attempts. Only `complete/` is used for
the final ABBA and independent Nsight evidence.

The older Sept19 host-only table remains a separate low-intrusion scale check.
It must not be summed with this experiment or interpreted as critical-path
latency.
