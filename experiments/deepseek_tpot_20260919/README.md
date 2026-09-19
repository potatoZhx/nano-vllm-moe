# DeepSeek TPOT optimization evidence

See [the report](../../docs/optimize_ops/deepseek_tpot_20260919.md) for implementation,
protocol, rejected candidates and validation boundaries.

One RTX 4090 (GPU 1), NUMA 0, 16 CPUInfer threads, BF16, batch 1,
MT-Bench first 40 prompts, greedy, 512 output tokens, EOS ignored:

| Model | Mean TPOT | P50 | P90 |
|---|---:|---:|---:|
| Qwen3-30B-A3B | 21.501 ms | 21.405 ms | 23.555 ms |
| DeepSeek-V2-Lite with fused kernels | 14.092 ms | 13.944 ms | 16.059 ms |

DeepSeek is 34.46% lower TPOT than Qwen under this protocol. The separate
DeepSeek ABBA comparison uses the common first 16 requests of four independent
processes: 15.3676 / 14.7235 / 14.4893 / 15.2312 ms. The two-run means are
15.2994 ms baseline and 14.6064 ms optimized, a 4.53% incremental improvement.
The full 34.46% model difference is not attributed entirely to the new code.

- `aligned.py`: serial-process benchmark entry point; both model families.
- `formal_comparison.json`, `formal_comparison.csv`: audited final results.
- `report.py`: validates token accounting, weight checks and paired comparisons.
- `aligned_qwen40`, `aligned_optimized40_b0`: complete 40-request runs.
- `aligned_baseline16_a0`, `aligned_optimized16_b1`, `aligned_baseline16_a1`:
  additional independent ABBA runs; B0 uses the first 16 of the complete run.
- `measured_source.tar.gz`, `environment.json`: measured production sources
  and package/hardware versions. Final promotion only changed the two route
  feature switches from opt-in to on by default.
- `regression_command.txt`, `regression_promoted_defaults.log`: 197 tests and
  20 subtests passed after default promotion.
- `promoted_auto_smoke`: 2x128 startup validation with all three feature
  environment variables removed. Not a formal performance comparison.

Every aligned run contains the exact invocation/environment, resolved config,
prompts, raw token outputs, per-request timings, speculative traces, calibration,
source hashes, runtime prefetch counts and resident weight sampling results.
Screening folders use 8x128; the two early legacy-runner folders use stochastic
8x512 and are not mixed into the final aligned comparison.

All three kernels now enable automatically. To reproduce the old execution
paths, explicitly set `NANOVLLM_DEEPSEEK_FUSED_QKV`,
`NANOVLLM_DEEPSEEK_ROUTE_GEMM` and `NANOVLLM_DEEPSEEK_ROUTE_PLAN` to `0`.

Version control retains the runners, aggregate results and validation log. Full
per-request outputs, traces, source snapshots and exploratory run directories
remain local in this experiment directory; rerun `aligned.py` to regenerate
them on a machine with the model weights and dataset.
