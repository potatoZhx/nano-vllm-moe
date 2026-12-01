# DeepSeek direct-active cache update experiment

This experiment adapts the segment-safe direct-active cache update selected for
Qwen to DeepSeek-V2-Lite while retaining DeepSeek's tuned Dynamic-K controller,
route policy, and byte-scaled transfer budgets.

The accepted values are now the DeepSeek `auto` defaults. The
`configs/experiments/deepseek_dynamic_k_cache_update_direct_all.toml` profile
is retained as an explicit alias:

- Dynamic K remains 3..6 with `online_guarded` acceptance estimation and
  round-robin rerouting.
- All segment-safe transfers write directly into the selected active slot.
- Staging remains disabled, as it already was in the DeepSeek baseline.
- Active capacity remains 42 slots per MoE layer. Tests at 43 and 44 slots did
  not improve TPOT and reduced KV capacity.

## Protocol

- GPU: one RTX 4090 (`CUDA_VISIBLE_DEVICES=0`)
- Model: `/data1/models/DeepSeek-V2-Lite`
- Dataset: MMLU-Pro validation, offset 0
- Batch size: 1
- Output: 64 tokens, temperature 0, EOS ignored
- CPUInfer: 16 threads, NUMA node 0, process affinity CPUs 0..63
- Correctness: resident weight sampling plus pending-transfer checks

The initial screen uses four requests. After the acceptance rule was changed to
allow a TPOT difference within 1 ms, one same-sample eight-request baseline and
candidate pair was retained; the remaining planned ABBA processes were not run.

## Result

| Case | Samples | Mean TPOT | Median TPOT | Verify hit | KV capacity | Weight check |
|---|---:|---:|---:|---:|---:|---|
| baseline, 42 slots | 8 | 20.515 ms | 21.037 ms | 79.70% | 2,816 tokens | pass |
| direct-active, 42 slots | 8 | **20.253 ms** | **19.903 ms** | 82.04% | 4,864 tokens | pass |
| direct-active, 43 slots | 4 | 19.119 ms | 18.855 ms | 84.57% | 3,328 tokens | pass |
| direct-active, 44 slots | 4 | 19.755 ms | 19.059 ms | 83.67% | 2,048 tokens | pass |

On the same eight requests, direct-active improves mean TPOT by 0.262 ms
(1.27%) and median TPOT by 1.134 ms. It therefore meets the specified 1 ms
acceptance tolerance. Direct-active also eliminates the old 528 MiB private
transfer-buffer reserve, restoring usable KV capacity from 2,816 to 4,864 tokens.

DeepSeek started from 42 active slots and zero staging slots. The earlier
40-active-plus-2-staging to 42-active conversion applied to Qwen. Raising
DeepSeek to 44 adds about 858 MiB of expert residency across its 26 MoE layers;
the measured KV capacity falls from 4,864 to 2,048 tokens and TPOT does not improve.

Raw results and the machine-readable selection are stored alongside this file.

## Larger Dynamic-K ranges

The direct-active runtime changes the cost balance, so K=3..7, K=3..8, and
K=3..9 were screened again on the same four requests. They did not improve on
K=3..6:

| Dynamic-K range | Mean TPOT | KV capacity | Result |
|---|---:|---:|---|
| 3..6 | **18.805 ms** | **4,864 tokens** | selected |
| 3..7 | 20.395 ms | 2,816 tokens | rejected |
| 3..8 | 21.553 ms | 2,560 tokens | rejected |
| 3..9 | 20.780 ms | 2,304 tokens | rejected |

K=3..8 exhausted memory at `gpu_memory_utilization=0.99` during cost
calibration. Its reported result required 0.985, while K=3..9 required 0.98.
Both consumed more CUDA-graph memory, and the controller rarely selected their
new upper endpoints.

## Full three-dataset benchmark

The promoted default completed all 314 requests with fixed 512-token outputs:

| Dataset | Requests | Mean TPOT | P50 | P90 | Decode rate |
|---|---:|---:|---:|---:|---:|
| MMLU-Pro validation | 70/70 | 19.358 ms | 19.306 ms | 21.645 ms | 51.99 token/s |
| MT-Bench | 80/80 | **18.789 ms** | 18.762 ms | 20.494 ms | 53.59 token/s |
| HumanEval | 164/164 | 19.379 ms | 19.384 ms | 20.242 ms | 51.67 token/s |

The request-weighted mean TPOT is 19.224 ms. Every request produced 512 tokens
without an output-validation error. Raw outputs are in
`/home/linke/benchmark_outputs/deepseek_dynamic_k_direct_default_20260915_full`.
