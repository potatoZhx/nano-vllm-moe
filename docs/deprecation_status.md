# Configuration deprecation status

Living companion to `config_inventory_and_deprecation.md` (the full evidence
inventory). This file tracks the status embedded in code annotations after the
2026-08 structural refactor:

* Code annotations live inline in `nanovllm/config/__init__.py`
  (`DEPRECATED(P0|P1|P2-x)` / `FIXED` comments) and in
  `nanovllm/config/env.py` (registry `grade` column).
* **Nothing is deleted.** Deprecated fields and code paths keep working for
  experiment reproducibility; grades document intent only.

## Grading summary

| Grade | Meaning | Action policy |
|---|---|---|
| kept | consumed by the two mainline benchmark paths (k6_vpb4 / k12_transfer_step) | safe to rely on |
| FIXED | value pinned by benchmarks or derived in validation | treat as constant; do not expose new knobs |
| absorb | env var slated to become a Config field | migrate on touch |
| P0 | dead: defined, never read anywhere | delete on next cleanup pass |
| P1 | only reachable from deprecated legacy paths (legacy prefetch runtime, layer-granular verify hooks, kt_kernel plumbing) | delete together with the legacy path |
| P2 | superseded experimental policies (kept for reproducibility of past experiments) | keep until the corresponding research line is closed |

## P0 (4 fields)

`Config.spec_verify_eager`, `Config.prefetch_draft_layer_enabled`,
`Config.gpu_plan_builder_enabled`, `Config.gpu_plan_builder_fallback`.

## P1 groups

legacy prefetch runtime (`prefetch_runtime_kind="legacy"`, `prefetch_strategy`,
`prefetch_global_queue_capacity`, `prefetch_use_*`, `prefetch_runtime_mode`
legacy options, `draft_prefetch_frontier_granularity` non-segment options),
layer-granular verify hooks (`prefetch_verify_layer_*`), `kt_method`.

## P2 groups

- P2-A: static/history TPOT v1 parameters (`draft_tpot_tv_ms`, stop_patience,
  lookahead credit, short-verify penalty, cost floor)
- P2-B: legacy stop rules (`first_increase`, `best_margin`, `lookahead`,
  `lookahead_hysteresis`, `bucket_lookahead`)
- P2-C: `alpha_threshold` stop policy
- P2-D: TPOT dynamic vpb experiment (`verify_prefetch_tpot_dynamic_budget_*`)
- P2-E: legacy CPU backends (`torch_packed`, `fused`, `kt_kernel`)
- P2-F: draft top-c experiment (`draft_top_c`, `draft_cuda_graph_cpu_backend`)
- P2-G: legacy cache strategies (`lfu`, `adaptive`, `lfu_rankguard*`, rank-guard params)
- P2-H: verify miss policies (`cache_fill`, `cache_fill_no_cpu`)
- P2-I: legacy reroute policies (`round_robin`, `drop_miss`,
  `bounded_cache_bias`, `similarity_replace`)
- P2-J: legacy acceptance protocols and `acceptance_threshold`
- P2-L: dual-queue prefetch runtime (complete implementation with dedicated
  bench; superseded on the TPOT mainline — confirm before any removal)

See `config_inventory_and_deprecation.md` §7 for the per-item evidence table
(definitions, consumers, benchmark entry points).
