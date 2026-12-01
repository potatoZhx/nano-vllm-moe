# DeepSeek-V2-Lite tuning: shared overlap and CPU threads (2026-09-10)

Base revision: `8cc20c28711fb9bdbc0d3f5ef0d1cd939c5d6c27`.

## Shared expert overlap: reverted

The candidate keeps the original wide BF16 shared MLP and executes it after GPU routed experts, before CPU experts finish. Routed scaling and merge order are preserved. It does not split or fuse shared GEMMs.

Fixed-input full-model CUDA graph A/B (CPU experts still computed live, same inputs/KV/cache/weights, no host prefetch during replay):

| Snapshot | Baseline ms | Overlap ms | Saved ms |
|---|---:|---:|---:|
| 12 | 48.8810 | 47.6517 | 1.2293 |
| 14 | 55.7633 | 54.5293 | 1.2341 |
| 16 | 45.0943 | 43.8487 | 1.2456 |

5 warmups and 30 randomized paired measurements per snapshot. All 210 paired final-hidden-state comparisons are bitwise equal. Diagnostic replay TPOT is invalid as an end-to-end measurement. Evidence: `paired_graph_results.json`, `paired_graphs.py`, `paired_full_v2/invocation.json`.

Default dynamic-K ABBA, 8 MMLU requests/run, 64 output tokens/request, temperature 0, cache 42/64, GPU 0, CPU affinity 0–31 and NUMA memory 0, 16 CPU threads:

| Run | Overlap | Mean TPOT ms |
|---|---|---:|
| auto_control_r0 | false | 22.862874 |
| auto_candidate_r0 | true | 22.850939 |
| auto_candidate_r1 | true | 23.454678 |
| auto_control_r1 | false | 22.547793 |

Control mean 22.705334 ms, candidate 23.152808 ms: 1.97% slower. Dynamic draft length, routes and acceptance differ, so this does not negate the fixed-input graph gain or isolate its cause. It does fail the requested default-promotion criterion. Production changes, option and associated test were reverted; archived in `shared_overlap_reverted.patch`, `test_deepseek_shared_overlap.py`, `verify_shared_overlap_ab.py`. The four targeted test files passed 58 tests before rollback.

## CPU expert threads

Same 26 previously captured real routing plans, synthetic deterministic weights/hidden states, 9-token bucket, 6 experts/token, BF16 backend, GPU 0, CPU affinity 0–63, NUMA memory and worker pool 0. Each variant has 5 warmups and 20 measured calls, CUDA graph variants use shuffled order. `bench_threads.py` checks CPU graph output against native reference, and stores reference output SHA-256 for cross-process/thread-count comparison. All 26 reference hashes match between 16 and 32 threads.

| Variant | 16 threads ms/layer | 32 threads ms/layer |
|---|---:|---:|
| CPU native | 1.176557 | 0.695456 |
| CPU graph | 1.214450 | 0.730859 |
| GPU routed graph | 0.486014 | 0.485044 |
| Routed CPU/GPU overlap then shared | 1.290878 | 0.833864 |

Evidence: `threads16_checked.json`, `threads32_checked.json`. The shared-overlap microbenchmark is an isolated test closure and does not require the reverted model implementation.

End-to-end CPU thread ABBA uses `run_threads.py`: same affinity 0–63 for both thread counts, GPU 0 and NUMA memory/worker 0, original production shared scheduling, maintained dynamic-K9 preset, verify buckets 2–10, 8 identical prompts, 64 output tokens, temperature 0, cache 0.65625. No operator timing instrumentation. Exact commands, environment and source diff recorded under each run's `invocation.json`; per-request profiles, output IDs and validation are saved. `summarize_threads.py` creates `aggregate.json`.


| ABBA run | CPU threads | TPOT ms | Verify ready ms/call | Draft ms/call | Verify calls | Draft calls |
|---|---:|---:|---:|---:|---:|---:|
| cpu16_r0 | 16 | 22.900215 | 43.8834 | 12.2398 | 139 | 435 |
| cpu32_r0 | 32 | 20.226107 | 33.9244 | 12.1976 | 148 | 415 |
| cpu32_r1 | 32 | 20.455926 | 33.8457 | 12.1126 | 150 | 423 |
| cpu16_r1 | 16 | 20.894175 | 43.3982 | 12.3116 | 119 | 427 |

Equal-sized runs give mean TPOT 21.897195 vs 20.341016 ms, a 7.107% reduction. Call-weighted verify latency is 43.659575 vs 33.884812 ms; draft latency 12.275382 vs 12.154672 ms. Acceptance is 87.007% vs 84.726%. The dynamic controller makes more, shorter verify calls after the CPU change. Consequently, the verify per-call reduction includes changed workload; the fixed-route microbenchmark above supplies direct evidence of CPU speedup at equal work.

Verify ready spans before ModelRunner.run_verify through acceptance-result consumption on the host (`spec_verify_accept_ready_ms`), not just a GPU kernel or CPU GEMM. Draft is `profile_spec_run_draft_infer_ms_total / profile_spec_run_draft_calls`. TPOT is decode time divided by 63 intervals for 64 generated tokens. Do not add per-call draft and verify times without accounting for their different call counts.

All 32 requests passed the fixed-length/output-structure validation. This is not an answer-quality evaluation. End-to-end greedy output digests match 0/8 between thread counts in either pair; repeated 16-thread runs match 1/8 and repeated 32-thread runs match 0/8. The pre-existing dynamic/cache/prefetch path is not bitwise deterministic end to end. Only the identical-input CPU replay establishes bitwise equality here; the exact cause of generation differences is not established.


## Default sampling and unrestricted-affinity check

`run_defaults.py` uses the same workload and GPU/NUMA memory placement, temperature 0.8, without setting process affinity. Control explicitly sets 16 CPU threads; candidate passes no thread-count flag and reads the new K9 preset. Results:

| Run | Threads | TPOT ms | Verify ready ms/call | Draft ms/call |
|---|---:|---:|---:|---:|
| sampling_cpu16 | 16 explicit | 24.793697 | 42.5453 | 12.4193 |
| sampling_default | 32 default | 22.922629 | 37.2108 | 12.3719 |

TPOT decreases 7.547%; all 16 requests pass output validation. This is one secondary A/B pair, not another ABBA. Metadata reports kt_num_threads=32 with no manual thread override; native log confirms WorkerPool [0:32]. Both runs allocate memory on NUMA 0. The new default still assumes enough local physical cores; runtime rejects insufficient affinity capacity.

Committed change scope: DeepSeek auto model profile and maintained K9 benchmark preset kt_num_threads 16→32, existing test assertions and documentation. Historical presets and Qwen unchanged. Configuration tests: 45 passed; git diff --check passed.
