# DeepSeek Dynamic-K adaptive cache-update benchmark

## Final configuration

The tuned DeepSeek-V2-Lite profile uses cache-resident round-robin draft
substitution, Dynamic K in the inclusive range 3..6, 42/64 resident experts,
9-layer draft segments, 12-layer verify segments, and the adaptive cache-update
limits 2/24/32/24 for draft-boundary, verify-boundary, in-flight, and step
budgets. Draft substitutions remain approximate and every result is verified.

Physical transformer layer 0 is dense. Only layers 1..26 are MoE, so the
physical draft segments [0, 9), [9, 18), and [18, 27) contain 8, 9, and 9 MoE
blocks.

## Reroute and Dynamic-K controls

All rows below use the same eight MMLU-Pro prompts, 64 output tokens, batch 1,
temperature 0, cache ratio 42/64, KT 16, GPU 0, and CPU affinity 0-63.

| Control | TPOT (ms) | Accepted / drafted | Acceptance | Mean K | Verify hit | Updates |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed K=4, round-robin, update off | 27.939 | 358 / 567 | 63.14% | 3.88 | 65.07% | 0 |
| Fixed K=4, entropy cache bias, update off | 39.099 | 297 / 809 | 36.71% | 3.91 | 65.08% | 0 |
| Dynamic K, entropy cache bias, update off | 27.197 | 204 / 323 | 63.16% | 1.08 | 65.17% | 0 |
| Fixed K=4, round-robin, update on | 19.536 | 391 / 442 | 88.46% | 3.91 | 80.32% | 1,316 |
| Fixed K=4, entropy cache bias, update on | 30.802 | 320 / 705 | 45.39% | 3.83 | 81.05% | 2,109 |
| Dynamic K, entropy cache bias, update on | 24.214 | 219 / 324 | 67.59% | 1.14 | 74.97% | 976 |

The fixed-K controls directly reject entropy cache bias for this DeepSeek
workload: its miss-rate gate does skip replacement, but the resulting dropped
miss contribution sharply lowers acceptance. The Dynamic-K entropy result also
shows why acceptance cannot be attributed to reroute alone: reducing mean K
from 3.91 to 1.08 raises aggregate acceptance from 36.71% to 63.16%.

## Dynamic-K range tuning

| Dynamic range | TPOT (ms) | Acceptance | Mean K | Verify hit |
| --- | ---: | ---: | ---: | ---: |
| 1..9 | 20.838 | 83.42% | 2.21 | 78.46% |
| 2..9 | 20.909 | 81.05% | 2.94 | 79.71% |
| 3..9 | 19.644 | 86.73% | 4.04 | 80.41% |
| 4..9 | 20.161 | 81.78% | 4.94 | 81.22% |
| 3..5 | 19.872 | 86.56% | 3.79 | 80.54% |
| **3..6** | **19.833** | **87.39%** | **3.94** | **79.71%** |
| 3..7 | 21.208 | 81.02% | 4.00 | 78.87% |

## Cache-update byte budget

A BF16 DeepSeek expert is 17,301,504 bytes (16.5 MiB), while a Qwen expert is
9,437,184 bytes (9 MiB), a 1.833x ratio. Scaling Qwen's count caps by this ratio
did not improve end-to-end behavior: the smaller instantaneous caps degraded
the evolving cache and caused more total updates.

| Control | TPOT (ms) | Acceptance | Verify hit | Updates | Submitted |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fixed K=4, base 2/24/32/24 | 19.536 | 88.46% | 80.32% | 1,316 | 21.21 GiB |
| Fixed K=4, byte-scaled 2/17/26/17 | 21.103 | 81.62% | 79.32% | 1,389 | 22.38 GiB |
| Dynamic K=4..9, base 2/24/32/24 | 20.161 | 81.78% | 81.22% | 1,480 | 23.85 GiB |
| Dynamic K=4..9, byte-scaled 2/17/26/17 | 22.505 | 73.43% | 78.91% | 1,634 | 26.33 GiB |

No controlled or final run recorded late prefetch bytes. The base caps were
therefore retained.

## Final ABBA validation

The final 3..6 Dynamic-K profile was run twice between two independent auto
processes. Each process used the eight-prompt protocol above and passed the
resident-weight correctness sampler.

| Group | Processes / requests | TPOT (ms) | Acceptance | Mean K | Verify hit | Updates / submitted | Late |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| auto | 2 / 16 | 24.107 | 80.04% | 3.63 | 81.79% | 8,102 / 130.55 GiB | 0 |
| **tuned adaptive** | **2 / 16** | **20.373** | **85.34%** | **3.88** | **79.45%** | **2,726 / 43.92 GiB** | **0** |

The tuned process means were 19.576 and 21.169 ms. Their combined mean is
6.96% below the historical 21.897 ms result and 15.49% below the paired current
auto mean.

Raw summaries:

- [Controlled reroute/cache study](controlled_study_r3/summary.json)
- [Dynamic-K and byte-budget tuning](controlled_study_r4/summary.json)
- [Dynamic-K maximum tuning](controlled_study_r5/summary.json)
- [Final ABBA validation](formal_abba_r4/summary.json)
