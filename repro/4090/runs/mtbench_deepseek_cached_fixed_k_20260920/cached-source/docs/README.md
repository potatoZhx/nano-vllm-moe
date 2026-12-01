# Documentation Index

Start with the repository [`README`](../README.md) for supported models,
validated defaults, installation, configuration, benchmark reproduction, and
experiment entry points. The plan and execution log below provide the complete
linear-integration audit trail.

## Living engineering docs

| Doc | Content |
|---|---|
| `architecture.md` | Layered architecture, request flow, MoE forward path, prefetch runtimes, config map |
| `deepseek_v2_lite_adaptation.md` | DeepSeek-V2-Lite implementation log, code walkthrough, issue analysis, feature matrix, single-GPU acceptance, beginner guide |
| `optimize_ops/deepseek_tpot_20260919.md` | DeepSeek fused MLA and draft routing kernels, numerical validation, and aligned Qwen/DeepSeek TPOT comparison |
| `features/file_driven_config.md` | Unified TOML schema, model/experiment profiles, CLI/Python precedence, and measured compatibility |
| `features/model_default_selection.md` | Current shared dynamic-K automatic defaults plus historical fixed-default A/B matrices, semantic checks, compact artifact provenance, and performance gates |
| `features/model_free_dynamic_k.md` | Shared Qwen/DeepSeek online + relative-logit-entropy + route-cache training-free policy with continuous graph-bucket MPC, acceptance/cost expert gates, automatic continuous fixed-oracle matrix, and capacity/device/workload gates |
| `unified_mainline_execution_log.md` | Chronological commits, real validation results, resource use, decisions, and invalid-result cleanup for the unified-mainline integration |
| `features/explicit_per_layer_slots.md` | Opt-in physical-layer expert-cache capacities and validation constraints |
| `features/dynanmick_profiling.md` | Opt-in NVTX, torch/nsys capture, verify-length buckets, and fine prefetch metrics |
| `features/verify_cuda_graph_bucket_completion.md` | Automatic fixed/dynamic draft-limit coverage for verify CUDA-graph buckets and graph-hit reporting |
| `features/device_lut_scalar_copy.md` | Opt-in persistent device-scalar publication for deferred expert-cache mapping updates |
| `features/batched_deferred_publication.md` | Ticket-ordered host commits with per-layer batched device cache publication |
| `features/compact_gpu_routes.md` | Fixed-shape Qwen verify routing with active GPU routes grouped before a zeroed inactive tail |
| `features/all_cpu_verify.md` | Qwen kt_direct verify mode that executes every routed expert on CPU |
| `features/verify_segment_size_decoupling.md` | Independent full-graph replay and logical verify metadata segment sizes |
| `features/post_replay_verify_submission.md` | Opt-in dual-queue verify submission after graph replay and blocking timing collection |
| `features/cached_e1_e5_workflow.md` | Clean-resource, disconnect-safe CACHED E1/A5 and E5 ablation execution plus stable collection |
| `features/cached_e6_sensitivity.md` | Two-axis CACHED sensitivity runs with same-GPU dynamic reference and explicit OOM/failure rows |
| `features/cached_e2_e4_analysis.md` | Strict acceptance/K, cache behavior, and non-additive latency aggregation with missing-field coverage |
| `features/cached_e7_overhead.md` | Actual online-overhead aggregation plus strict verify-boundary summary import and failure reporting |
| `features/cached_driver_plotter.md` | Disconnect-safe phase driver, validated resume, and repository-local E1--E7 PNG/PDF rendering |
| `config_inventory_and_deprecation.md` | Full inventory of every config field / env var / preset with keep/deprecate grading (P0/P1/P2) |
| `formal_problem_definition.md` | Formal problem statement of the offloading + speculative TPOT optimization |
| `system_design_report.md` | Overall system design |
| `migration_design.md`, `migration_design_review.md` | Migration design from the early prototype |
| `phase2_design.md`, `phase2_post.md`, `phase2_post_spec_cpu_parallel_gpu_schedule_design.md` | CPU-expert phase 2 design (CPU∥GPU scheduling) |
| `phase3_design.md`, `phase3_implementation_report.md` | Speculative phase 3 design |
| `cpu_expert_imlementation_design.md` | CPU expert execution design |
| `kt_direct_cpu_moe_plan.md`, `kt_kernel_adaptation_report.md` | KTransformers backend adaptation |
| `draft_reroute_plan.md` | Draft expert-reroute design |
| `prefetch_redesign_plan.md` | Predictive prefetch redesign |
| `logging_implementation_spec.md` | Logging spec |
| `demo_analysis.md`, `final_review_summary.md`, `post_experiment_optimization.md` | Analyses and reviews |

## Decision records

`optimize_ops/` — TPOT stop-policy analysis and verify cost model decision records
(referenced by the config deprecation inventory), including
`model_free_dynamic_k_optimization_20260906.md` for the complete two-model
training-free implementation, experiment, cleanup, and validation ledger, plus
the per-commit Qwen, DeepSeek, unified guarded, adaptive-risk, capacity,
physical-device, request-isolation, continuous-MPC, route-cost-shadow,
paired-cost-risk, active-route-cost, low-capacity-active,
acceptance-route-gate, 10%--30% capacity-matrix, disjoint-workload, automatic
workload-axis runner, output-memory-reserve, post-reserve output-generalization,
DeepSeek K1..9/workload-matrix, online/logits accuracy-gate, Brier-gate, and
Brier disjoint-request validation, and reusable fallback-staging node records:
`model_free_dynamic_k_qwen_20260906.md`,
`model_free_dynamic_k_deepseek_20260906.md`,
`model_free_dynamic_k_unified_guarded_20260907.md`,
`model_free_dynamic_k_adaptive_risk_20260907.md`,
`model_free_dynamic_k_capacity_generalization_20260907.md`, and
`model_free_dynamic_k_device_generalization_20260907.md`,
`model_free_dynamic_k_request_isolation_20260907.md`, and
`model_free_dynamic_k_continuous_mpc_20260907.md`, and
`model_free_dynamic_k_route_cost_shadow_20260907.md`, and
`model_free_dynamic_k_paired_cost_risk_20260907.md`, and
`model_free_dynamic_k_route_cost_active_20260907.md`, and
`model_free_dynamic_k_low_capacity_active_20260907.md`, and
`model_free_dynamic_k_acceptance_route_gate_20260907.md`, and
`model_free_dynamic_k_capacity_matrix_20260907.md`, and
`model_free_dynamic_k_workload_generalization_20260907.md`, and
`model_free_dynamic_k_workload_axis_runner_20260907.md`, and
`model_free_dynamic_k_output_memory_reserve_20260907.md`, and
`model_free_dynamic_k_output_generalization_validation_20260908.md`, and
`model_free_dynamic_k_deepseek_k9_matrix_20260908.md`, and
`model_free_dynamic_k_logits_accuracy_gate_20260908.md`, and
`model_free_dynamic_k_brier_gate_20260908.md`, and
`model_free_dynamic_k_brier_disjoint_validation_20260908.md`, and
`model_free_dynamic_k_fallback_staging_20260908.md`, and
`model_free_dynamic_k_route_work_cost_20260908.md`, and
`model_free_dynamic_k_default_promotion_20260908.md`, and
`model_free_dynamic_k_joint_route_controller_20260910.md`.

## Archive

`archive/` — dated experiment reports, validation trails, PDF transcripts, and historical sub-project summaries, frozen as-is. Nothing under `archive/` is referenced by runtime or benchmark code.

Research narrative summaries also live at the repo level in `archive/motivation/`.
