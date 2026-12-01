# Qwen Dynamic-K adaptive cache-update three-dataset benchmark

Profile: qwen_dynamic_k_cache_update_adaptive_budget. All requests generated
512 output tokens with batch 1, standard sampling at temperature 0.8, ignored
EOS, 31.25% expert cache, maximum K=9, and KT 16.

| Dataset | Requests | TPOT mean / p50 / p90 (ms) | Acceptance | Mean K | Verify hit | Updates / submitted | Late |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MMLU-Pro | 70 | 23.979 / 24.060 / 25.558 | 88.04% | 8.918 | 86.76% | 759,501 / 6,675.30 GiB | 0 |
| MT-Bench | 80 | 23.923 / 23.780 / 26.247 | 86.72% | 8.911 | 87.97% | 860,096 / 7,559.44 GiB | 0 |
| HumanEval | 164 | 25.371 / 25.456 / 26.982 | 87.76% | 8.910 | 81.55% | 1,955,704 / 17,188.80 GiB | 0 |

Each Qwen BF16 expert is 9,437,184 bytes (9 MiB). Direct accepted/drafted
counts, K distributions, cache-hit denominators, and cache-update byte totals
are recorded in
[aggregate_summary.json](qwen_dynamic_k_cache_update_adaptive_budget/aggregate_summary.json).
