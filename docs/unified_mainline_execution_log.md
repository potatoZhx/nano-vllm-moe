# Unified mainline execution log

This is the single chronological ledger for the implementation of
[`unified_mainline_plan.md`](unified_mainline_plan.md).  Feature documents remain
the authoritative detailed records for commands, raw-result locations, and
technical boundaries; this file connects them into one auditable process.

## Repository and history contract

- Worktree: `/home/linke/nano-vllm-moe-unified`
- Branch: `integration/unified-mainline`
- Base: `3979ea5`
- History rule: linear feature commits only; no merge commits and no separate
  follow-up fix commits. A defect found before a feature commit is corrected in
  that feature. A later defect must be amended/fixed up into its owning feature
  before final delivery.
- Raw results, CSV, plots, and profiles stay in ignored `results/`; Git contains
  code and documentary evidence only.
- Erroneous, superseded, or otherwise invalid result source files are deleted
  after correction. Their cause and disposition remain in the relevant feature
  document and in the cleanup ledger below.

## Experiment resource policy

Single-GPU work may run in parallel when every process has one clean physical
GPU, a sufficient disjoint CPU set, and no resource overlap or interference.
The GPU index is not fixed. Long-running experiments use a disconnect-safe
background service or equivalent, with log, PID/service identity, exit status,
and artifact path recorded. Short unit/CUDA lifecycle suites may run in the
foreground. The completed integrations below used clean RTX 4090 resources.

## Pre-implementation mainline audit protocol

Before every plan item, inspect the current branch's implementation, consumers,
configuration, tests, and file history. Classify the feature as complete,
partial, or absent. Never reimplement a complete capability or mechanically
overwrite a newer mainline equivalent with source-branch code; for a partial
feature, add only the missing end-to-end behavior and regress the retained
path. The per-item classification is recorded here before its commit.

Commit-10 audit classification: **partial**. The mainline already contains
segmented verify CUDA-graph capture/replay, `_enqueue_verify_segment_metadata`,
async host-buffer acquisition/growth, and `complete_verify_round` on the
segmented path. It does not yet provide an independent graph segment override,
logical metadata boundaries for a full-model graph, metadata-sized host pools,
or full-graph round completion. Implementation therefore targets only those
gaps and reuses the existing mechanisms.

Commit-11 audit classification: **partial**. The mainline already contains the
dual-queue segment-start publication and pre-replay submission path, the
`_prefetch_runtime_lock`, CUDA-event segment timing and polling lifecycle, and a
separate non-dual-queue boundary worker. It does not expose post-replay
dual-queue submission or blocking timing collection as engine configuration.
Implementation therefore adds only those two opt-in scheduling controls. The
withdrawn dual-queue async-submit design is not restored, and the existing
non-dual-queue worker remains unchanged.

Commit-12 audit classification: **partial**. The mainline already contains the
`cached` experiment profile, the modular evaluation TPOT benchmark, the
`k12_transfer_step` A5 preset, the failure-isolated three-dataset suite, tracked
acceptance-predictor and slot-profile artifacts, and the valid ignored reroute
profile. It does not contain an active resource guard, cumulative A0--A5
orchestrator, explicit CACHED A5/E1 entry, or evaluation collector. The source
scripts at `exp/cached-eval-v2@c4790f5` also hard-code the old repository,
Python environment, GPU/CPU pair and artifact locations; contain a guard option
name bug; and document a collector label map that is not implemented. The
integration therefore reuses the evolved mainline benchmark/suite and restores
only the missing workflow with corrected, configurable resource and artifact
handling.

Commit-13 audit classification: **absent at workflow level, with reusable
primitives present**. The current mainline has generic benchmark cache-ratio
and draft-K grids plus commit 12's resource guard, artifact/config plumbing,
MMLU conversion, background-run contract, and profile metric collector. It has
no E6 two-axis orchestrator, same-resource dynamic reference, point manifest,
OOM/failure classification, or sensitivity collector. The source
`run_sensitivity.py` at `exp/cached-eval-v2@c4790f5` hard-codes its old paths,
checks resources only once per sweep, stops at the first failed point, omits
the dynamic point from dry-run, and has no machine-readable failure record.
The integration will reuse the current primitives and implement only the
missing E6 workflow, while retaining the source experiment definitions.

Commit-14 audit classification: **partial**. The mainline already contains
per-request speculative traces, cache/prefetch/profile counters, commit 12's
basic speculative-metric collector, and a separate production TPOT latency
breakdown implementation. It does not contain the CACHED E2 acceptance-by-
position/K-distribution aggregation, E3 cache-behavior table, or E4 per-round
mechanism busy-time table. The source analyzer at
`exp/cached-eval-v2@c4790f5` exists, but discovers only one profile directory
per dataset, silently skips empty files, treats absent graph-path cache-miss
counters as a 100% hit rate, averages CPU route ratios without reporting the
scope, and converts missing latency fields to zero. The integration will reuse
the current profile schema and helpers while restoring these three tables with
strict discovery and explicit missing-field semantics.

Commit-15 audit classification: **partial**. The mainline already implements
and exports the online counters E7 needs: acceptance readback count/time,
verify-cost proxy compute count/time, draft/verify visible prefetch overhead,
verify prefetch bookkeeping, and metadata bytes. It also already contains the
full verify-boundary on/off benchmark and CPU-work-matched comparison builder.
No duplicate engine instrumentation or boundary runner is needed. What is
missing is the offline E7 aggregator and a stable import of the boundary
summary. The source `analyze_overhead.py` at
`exp/cached-eval-v2@c4790f5` additionally mistakes predicted verify latency for
estimator execution overhead, turns missing counters into zeros, uses the old
single-profile-directory discovery, and is not connected to the boundary
benchmark. Integration will address only those aggregation and wiring gaps.

Commit-16 audit classification: **partial**. The mainline already contains the
resource guard, disconnect-safe E1/E5 and E6 runners, collectors, E2--E4/E7
analyzers, and verify-boundary benchmark delivered or retained by commits
12--15. It has no repository-local end-to-end driver or plotter. The source
`run_cached_eval_driver.sh` at `exp/cached-eval-v2@c4790f5` is a hard-coded,
foreground-only four-command sequence without phase selection, manifests,
resume validation, analysis, boundary import, or plotting. Plotting exists
only in the external `cached-eval-v2-pack`; it assumes the old directory and
CSV schemas and writes beside the script. Integration will orchestrate the
existing stage tools rather than duplicate them, add validated phase/point
resume, and adapt the external plotting semantics to explicit local inputs and
ignored PNG/PDF outputs. Historical generated figures will not be copied.

Commit-17 audit classification: **configuration gap; no missing runtime
feature**. The mainline already contains every eligible production mechanism:
the Qwen B2 production-diagnostic gate, B4 fused cache-LUT publication, B7a
recent-verify phase-1 with budget two, predictive prefetch, fixed/dynamic draft
policies, and completed verify graph buckets; DeepSeek already has its complete
fixed-K=4 production path. Before this selection the Qwen automatic model
profile was intentionally empty, while the DeepSeek profile recorded the
commit-2 baseline. The benchmark presets already carried the established Qwen
B2+B4+B7a settings and the DeepSeek control. Therefore this commit did not
reimplement any runtime path. The measured matrix compared the existing Qwen
combination against one-at-a-time removals and acceptance-predictor-free fixed
K=6, compared the existing B4/B7a controls singly and jointly on DeepSeek, and
promoted only the fastest semantically valid combinations into the two model
profiles.
The default-off dynanmick/CACHED controls and all opt-in features from commits
3--4 and 6--16 are excluded from the matrix.

## Chronological implementation ledger

| # | Commit | Feature and source | Actual acceptance | Detailed record |
|---:|---|---|---|---|
| 1 | `201eae3` | File-driven, model-aware configuration; integration implementation based on `3979ea5` interfaces | 27 config tests passed; Qwen one-round control/candidate both `26.959701 ms/token` with identical tokens | [`features/file_driven_config.md`](features/file_driven_config.md) |
| 2 | `6fefd94` | Complete DeepSeek-V2-Lite; original `5b13ac3` + `d16cece` combined | 93 affected tests passed; official greedy prefix and single-GPU heter/spec/graph/prefetch accepted; unified TPOT `23.576991 ms/token`. The final `22.119 ms/token +2%` gate remains a commit-17 obligation, not a claim of this feature commit | [`deepseek_v2_lite_adaptation.md`](deepseek_v2_lite_adaptation.md) |
| 3 | `8c05ade` | Explicit physical-layer slot allocation; `dynanmick@d1c6da6`, retained at `618b306` | 57 targeted and 77 affected tests passed | [`features/explicit_per_layer_slots.md`](features/explicit_per_layer_slots.md) |
| 4 | `a2f0174` | Complete dynanmick profiling toolchain; `d1c6da6` through retained `618b306` functionality | 132 tests + 3 subtests passed; nsys, torch trace, and metric smokes succeeded | [`features/dynanmick_profiling.md`](features/dynanmick_profiling.md) |
| 5 | `8b48869` | Verify graph bucket completion from `K` to `K+1`; unified integration implementation | 146 tests passed; graph fallback `11→0`, identical 32 tokens, TPOT `341.055030→64.099527 ms/token` in the deliberate under-covered A/B | [`features/verify_cuda_graph_bucket_completion.md`](features/verify_cuda_graph_bucket_completion.md) |
| 6 | `6c07047` | Persistent device scalar-copy publication; `d1c6da6`, retained at `618b306` | 51 tests passed, including CUDA nondefault-stream lifecycle and CPU/device state equivalence | [`features/device_lut_scalar_copy.md`](features/device_lut_scalar_copy.md) |
| 7 | `ffd90b3` | Batched deferred publication; `d1c6da6`, retained at `618b306` | 84 tests + 3 subtests passed; repeated eviction/remap and CPU/CUDA equivalence covered | [`features/batched_deferred_publication.md`](features/batched_deferred_publication.md) |
| 8 | `7db5eb9` | Compact fixed-shape GPU routes; `d1c6da6`, retained at `618b306` | 117 tests passed; deterministic order, inactive-tail zeroing, exact numeric comparison, and CUDA Graph replay covered | [`features/compact_gpu_routes.md`](features/compact_gpu_routes.md) |
| 9 | `a0ddaae` | Qwen all-CPU expert verification; `d1c6da6`, retained at `618b306` | 100 tests passed; kt_direct all-route submission, metadata/counters, and CUDA Graph replay covered | [`features/all_cpu_verify.md`](features/all_cpu_verify.md) |
| 10 | `5febb43` | Graph/metadata verify segment decoupling; partial-mainline gap from `d1c6da6`, retained at `618b306` | 115 tests passed; full-graph logical boundaries, metadata-sized host pools, round lifecycle, and retained segmented path covered | [`features/verify_segment_size_decoupling.md`](features/verify_segment_size_decoupling.md) |
| 11 | `9331994` | Post-replay verify submission scheduling; partial-mainline gap retained at `dynanmick@618b306` | 129 tests passed; retained pre-replay path, exact post-replay order, lock/round lifecycle, independent timing block, and real CUDA event drain covered | [`features/post_replay_verify_submission.md`](features/post_replay_verify_submission.md) |
| 12 | `ca43e56` | CACHED E1/E5 workflow; missing infrastructure from `exp/cached-eval-v2@45d0eae`, retained at `c4790f5` | 54 tests passed; six-rung and three-workload dry-runs passed; detached clean-resource A0 smoke completed and collector emitted the expected row | [`features/cached_e1_e5_workflow.md`](features/cached_e1_e5_workflow.md) |
| 13 | `449f43b` | CACHED E6 sensitivity; missing workflow from `exp/cached-eval-v2@45d0eae`, retained at `c4790f5` | 62 tests passed; both full matrices passed dry-run; isolated parallel cache, fixed-K, and same-GPU dynamic smokes completed and collected | [`features/cached_e6_sensitivity.md`](features/cached_e6_sensitivity.md) |
| 14 | `aad7418` | CACHED E2--E4 mechanism analysis; partial-mainline gap from `exp/cached-eval-v2@45d0eae`, retained at `c4790f5` | 38 tests passed; fixture and real A5 smoke profile produced all six strict CSVs with explicit missing-field semantics | [`features/cached_e2_e4_analysis.md`](features/cached_e2_e4_analysis.md) |
| 15 | `856899a` | CACHED E7 overhead analysis; partial-mainline gap from `exp/cached-eval-v2@45d0eae`, retained at `c4790f5` | 45 tests passed; actual online timers, missing coverage, current boundary comparison schema, failures, and a real profile smoke were validated | [`features/cached_e7_overhead.md`](features/cached_e7_overhead.md) |
| 16 | `3f26d19` | Complete CACHED driver and plotter; partial-mainline gap from `exp/cached-eval-v2@45d0eae`/`c4790f5` plus external archived plotters | 57 tests passed; full seven-phase dry-run, detached A0+A5-to-analysis/plot smoke, validated resume, and all eight PNG/PDF render paths passed | [`features/cached_driver_plotter.md`](features/cached_driver_plotter.md) |
| 17 | current feature commit | Fastest validated model defaults; existing B2/B4/B7a and fixed-K paths audited in place | 68 targeted tests passed; Qwen 24/24 at `26.602455 ms/token` with exact greedy control tokens; DeepSeek 1/1 at `21.544278 ms/token` with stable official greedy prefix | [`features/model_default_selection.md`](features/model_default_selection.md) |

All experimental features in commits 3, 4, and 6--16 remain disabled in every
production/model profile and do not participate in production default
selection.

## Invalid-result cleanup ledger

No known invalid raw result remains for completed commits 1--17. The detailed
feature documents record the exact deleted paths or artifact classes. The main
causes encountered were:

- new-test import/fixture/assertion errors (commits 3, 4, 6, 8, and 9);
- combined torch+nsys CUPTI subscribers, obsolete CLI spelling, a wrong reroute
  artifact type, incomplete profile snapshots, and an externally occupied GPU
  (commit 4);
- historical broad-suite collection debt and a rejected 64-token A/B whose
  final limit token differed (commit 5); and
- broad-run outputs that intentionally reproduced baseline failures and were
  therefore unsuitable as clean acceptance sources (commit 5); and
- hidden-GPU auto-profile mismatch, archived benchmark-path debt, and a
  busy-resource `wait=False` timing observation (commit 11); and
- direct parquet input in an environment without parquet support, plus a
  superseded pre-regression-test JUnit (commit 12); and
- a parallel distributed-port collision, a same-GPU variable initialization
  error, and superseded JUnits/smoke batches (commit 13);
- a passing but superseded pre-regression-expansion JUnit (commit 14); and
- an unrelated baseline test selection that referenced an absent historical
  dual-queue benchmark script; its failed JUnit was deleted before the correct
  E7/boundary acceptance run (commit 15); and
- a new-test fixture directory error, superseded passing JUnits, and generated
  figures replaced after layout, single-dataset offset, dynamic-K coordinate,
  missing-cache legend, and missing-value corrections; a plotting invocation
  with the dependency-free engine environment failed before producing files
  and was rerun in the documented plotting environment (commit 16); and
- a restricted-affinity DeepSeek launch, a missing-input zero-request Qwen
  launch, a pre-measurement CPU-overlap launch, two stale unit-test assumptions,
  a zero-test JUnit caused by a misspelled filename, and a nondeterministic
  DeepSeek scalar-repeat semantic source. The zero-test JUnit, scalar-repeat
  directory, and mixed repeat log were moved to recoverable trash; the other
  invalid sources had already been deleted before valid reruns (commit 17).

After each correction, the invalid JUnit/result directories were removed and a
clean result was regenerated at the path cited by the feature document.

## Current continuation point

Commits 1--17 are complete through measured selection of both production model
defaults. The next plan item is commit 18, the unified-mainline README rewrite.
Its results will be appended here only after it actually completes.
