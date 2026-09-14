# Qwen Dynamic K with SVIP entropy

`qwen_dynamic_k_cache_update_adaptive_budget` now uses the SVIP entropy
acceptance lower bound

```text
alpha_entropy = clamp(1 - sqrt(gamma * H(q)), 0, 1)
```

with `gamma=0.2`. The draft distribution is sampled after every proposed
token. This value replaces the accepted-prefix history as the Dynamic-K
acceptance input. Verify outcomes therefore do not update the online
acceptance posterior in this profile.

This is an adaptation of [SVIP](https://arxiv.org/abs/2411.18462) to the
existing TPOT planner, rather than SVIP's threshold-only stopping rule. The
following existing controls remain active:

- causal runtime-cache route/reroute confidence, combined with entropy before
  the Dynamic-K decision;
- the `active + joint_work` route-conditioned verify-cost learner;
- continuous K choices 1..9 and verify buckets 2..10;
- predictive reroute confidence and adaptive cache-update budgets.

## GPU smoke test

The smoke test used GPU2, one MMLU-Pro prompt, batch 1, temperature 0.8, and a
fixed 64-token output. It is a functional check, not a performance comparison.

| Metric | Result |
|---|---:|
| Status / fixed output | ok / 64 tokens |
| TPOT | 27.588 ms |
| Accepted / drafted | 33 / 35 (94.29%) |
| Actual K histogram | K1=27, K2=2, K4=1 |
| Entropy signals | 35 / 35 drafted tokens |
| Entropy alpha min / mean / max | 0.4210 / 0.9164 / 1.0000 |
| Causal route signals | 35 / 35 |
| Route-confidence discounts | 4 |
| Accepted-prefix history observations | 0 at every depth |
| Route-cost observations seen in traces | 57 |
| Adaptive verify-budget feedback | 120 |
| Prefetch submit / completed / consumed / late | 1840 / 1861 / 9049 / 0 |

The resolved configuration is in the local benchmark output at
`/home/linke/benchmark_outputs/qwen_svip_entropy_smoke_r2_20260914/qwen_dynamic_k_cache_update_adaptive_budget/mmlu_pro/resolved_config.json`.
The raw result and per-step profile are referenced by `smoke_summary.json`.

## Validation

The focused flow test fixes entropy alpha at 0.64 and supplies a causal runtime
route factor of 0.25. It verifies the resulting alpha sequence `[0.64, 0.32]`,
zero accepted-prefix observations, and a live route-cost observation. Config
tests also verify that the Qwen profile selects `svip_entropy` while preserving
the reroute and adaptive cache-update settings.

