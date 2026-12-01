# Qwen direct-active host decision overhead

**Completed follow-up (2026-09-21):** Use the
[full exposure analysis](../../results/overhead_critical_path_20260921/report.md)
and its [replacement single-column table](../../results/overhead_critical_path_20260921/overhead_table.tex)
for the paper's overhead discussion. It includes incremental entropy and
estimator GPU work, cache/metadata management, nested consumer waits, ABBA
sensitivity and independent Nsight validation. The measurements below remain
a separate host-only scale check.

**Interpretation update (2026-09-21):** These measurements quantify host work,
not exposed critical-path latency. The original paper table must not be used
to infer an additive TPOT penalty. See the
[critical-path review and revised table proposal](critical_path_review_20260921.md)
for scheduling classification, missing exposure measurements and the minimal
follow-up protocol. Raw measurements and original generated outputs remain
unchanged.

This is the small follow-up to the MT-Bench A5 experiment. It measures actual
host execution time for Dynamic-K prediction/stop decisions, supporting host
work, and acceptance-signal readback. It reuses the prefetch runtime counters
for draft/verify submission and explicit host drain synchronization.

The experiment does not modify production files. `instrument.py` creates a
process-local version of `SpeculativeEngine.speculative_step` with five
disjoint `perf_counter_ns` regions. Removing the inserted AST nodes recovers
the original method exactly. Request-state preparation and estimator
`read_outputs` are timed with two additional wrappers. No CUDA synchronization
is added. GPU estimator execution inside the draft graph is outside this
measurement and must not be claimed as part of the host-controller subtotal.

## Protocol

- Qwen3-30B-A3B `auto`, direct-active all, 42 average active slots/layer,
  0 staging slots, Dynamic K1–9, SVIP reroute entropy, joint-work route cost.
- Physical RTX 4090 GPU2, CPUs 64–96, 16 KT threads, BS1, 25 KV blocks.
- First eight frozen MT-Bench prompts from the A5 plan; greedy, ignore EOS,
  512 output tokens per request, seed 42+i.
- Four independent model processes, in order: control, timed, timed, control.
  Each has its own initialization, calibration and separate warmup.
- Controls execute the original method. Timers are installed only after
  calibration and warmup. Per-request before/after prefetch deltas exclude
  warmup, and timer arrays are cleared before each measured request.
- Normalize by total speculative rounds and total `(output_tokens - 1)`;
  use the measured timed runs' decode wall time for the percentage column.
  Host work may overlap GPU execution. Do not add the rows to claim an
  end-to-end overhead, or add background busy time to these rows.

`decision` includes cost prediction, action evaluation and the stop test,
including existing policy diagnostics. `support` combines initial round
setup, pre-draft policy preparation, returned signal processing, cost feedback,
and request-state preparation. General token append/KV maintenance and
background cache metadata work are not included in the subtotal.

## Source isolation and failed first attempt

The first attempt in `results/overhead_direct_active_20260919/` was invalidated
when another task changed shared production files during its first control.
The next process refused to start because the source hashes no longer matched.
The first control's summary also records `source_hashes_match_at_end=false`.
Keep these files as a failure record; exclude them from all paper statistics.

The source snapshot in
`results/overhead_direct_active_20260919_source_snapshot/` was reconstructed from
the first plan's commit and saved diff. All 160 repository files listed in the
first plan's source manifest were checked against their original hashes.
The snapshot preserves the Qwen implementation used at the start of this task
while other work continues in the shared checkout. Its
`snapshot_provenance.json` records the source plan and verified hashes.

The valid rerun uses that isolated snapshot:

```bash
/home/linke/miniconda3/envs/nano_moe_refactor/bin/python -u \
  results/overhead_direct_active_20260919_source_snapshot/experiments/overhead_direct_active_20260919/run.py \
  --output /home/linke/nano-vllm-moe-dynamic-k-adaptive/results/overhead_direct_active_20260919_r2 \
  --samples 8 --output-tokens 512 --gpu 2 --cpus 64-96
```

The runner requires a fresh output directory. The per-case commands, resolved
configuration, generated instrumented method, timer floor, every timer sample,
requests, traces and source hashes remain in the result directory.

## Validation and postprocessing

The process-local instrumented method passed the existing flow tests selected
by `model_free or svip or draft_verify_accept_flow or draft_steps_are_limited`:
28 passed, 21 deselected, 4 subtests passed. The JUnit record is under the first
attempt's directory; these CPU checks preceded the source changes. The runner
also verifies timer counts against actual drafted tokens/rounds, and the
analyzer independently repeats that accounting.

```bash
/home/linke/miniconda3/envs/ktransformers/bin/python \
  experiments/overhead_direct_active_20260919/analyze.py \
  --output results/overhead_direct_active_20260919_r2
```

Outputs include a Chinese audit report, raw/unrounded table CSV, a single-column
booktabs LaTeX table, 3.5-inch PDF/PNG preview, a short English paper paragraph,
and JSON statistics/provenance. The small ABBA comparison measures sensitivity
of live execution, not the causal timer cost: calibration, cache state and
timing-dependent controller trajectories may differ between processes.

## Completed result

The isolated rerun completed all 32 requests (16 timed, 16 control), with source
hashes unchanged in all four processes. The timed requests contain 2,242
speculative rounds, 8,176 decode-token intervals and 6,550 K evaluations.
Mean evaluation time is 268.65 microseconds (P95 420.42 microseconds). The
measured host-controller subtotal is 341.05 microseconds/token, or 1.67% of
decode wall time. Timed/control TPOT is 20.4115/20.5239 ms; the -0.55% live-run
difference is a sensitivity check, not a speedup attributable to timing.

The paper table uses only these timed requests for every row. Draft/verify
host submission is 5.320/3.170 ms per round. Both rows can overlap GPU work.
The 3.5-inch table preview was inspected; the LaTeX source requires `booktabs`.
The preview PDF is rendered from the same values with Matplotlib, not compiled
from LaTeX (no TeX engine is installed in this environment).

See [the completed report](../../results/overhead_direct_active_20260919_r2/report.md),
[LaTeX table](../../results/overhead_direct_active_20260919_r2/overhead_table.tex),
[PDF preview](../../results/overhead_direct_active_20260919_r2/overhead_table.pdf),
and [paper paragraph](../../results/overhead_direct_active_20260919_r2/paper_paragraph.tex).
