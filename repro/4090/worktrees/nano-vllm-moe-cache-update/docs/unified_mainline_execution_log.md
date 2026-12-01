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

Commit-1 audit classification: **partial**. The `3979ea5` baseline already has
the flat runtime `Config`, ordered domain validators, compatibility environment
registry, and benchmark-local Qwen presets. It has no engine-owned TOML schema,
model/experiment profiles, generic configuration CLI, automatic model/hardware
selection, effective-config dump, or `LLM(..., config=...)` resolver. The
integration therefore preserves the flat runtime contract and existing values
while moving public option ownership and resolution into the missing
engine-level layer.

Commit-2 audit classification: **absent at model-runtime level**. After commit
1, the profile/schema framework can name DeepSeek-V2-Lite, but the current
mainline still has no DeepSeek model class, MLA/YaRN attention handling,
dense-first-layer/shared-expert composition, continuous MoE-layer mapping,
weight/KV loading, or model-specific heter/spec/graph/prefetch execution. The
two source commits split the core model and a required predictive-prefetch
correction. They are integrated as one complete feature so the branch never
contains the known incomplete intermediate state.

Commit-3 audit classification: **partial**. The mainline already supports a
single scalar capacity, profile-weighted allocation, physical-layer lookup,
and capacity-bucket compilation; the source revision additionally supplies a
per-layer Config field and loader lookup. It does not provide the unified
schema/CLI surface, DeepSeek dense-layer indexing contract, all capacity and
mutual-exclusion checks, benchmark wiring, or tests. Only those missing public
and validation pieces are added around the retained allocation machinery.

Commit-4 audit classification: **partial**. The current runtime already has a
split `ProfilingMixin`, CUDA-graph execution, prefetch runtimes, and several
coarse counters. The dynanmick source contains the missing NVTX/CUDA-profiler
ranges, separate torch/nsys paths, verify-length buckets, fine publication and
segment metrics, plus a terminal-segment statistics bug. The integration adapts
those retained capabilities to the newer split runtime, keeps existing counters,
and includes the `is_last_segment=is_last` correction in the same feature.

Commit-5 audit classification: **partial**. `3979ea5` already documents and
enforces in one benchmark guard that a verify request for draft limit K can
contain K+1 tokens. Engine graph capture, host-buffer sizing, config dumps, and
profiles still consume the uncompleted explicit bucket list, allowing eager
fallback. This feature promotes the known constraint into one normalized
engine contract and reuses the existing graph/counter paths rather than adding
a second capture implementation.

Commit-6 audit classification: **absent as a selectable publication mode, with
the deferred cache path present**. The mainline already owns persistent cache
LUTs, generation-checked deferred tickets, and the B4 fused-update alternative.
It lacks dynanmick's persistent device-scalar source tensors, device-to-device
publication path, lifecycle guarantee, and public mutual-exclusion rules. The
integration adds only that opt-in mode to the existing cache state machine.

Commit-7 audit classification: **absent as a batched mode, with sequential
deferred publication present**. Ready tickets are already committed one at a
time with correct generation and host-state handling, and commit 6 provides a
second scalar publication strategy. What is missing is final-state-derived,
per-layer vector publication that remains equivalent under repeated evictions
and remaps. The implementation keeps ticket order and non-deferred behavior,
then batches only the device publication step.

Commit-8 audit classification: **absent as a compact-route mode, with the full
route-major verify path present**. Qwen kt_direct hybrid verification already
separates CPU misses and cached GPU routes and can capture the fixed full route
shape. It lacks deterministic active-prefix compaction, inactive-tail clearing,
active-only group sizes, and a public Qwen-only switch. The feature augments
that retained path without changing graph tensor shapes or CPU metadata.

Commit-9 audit classification: **absent as an end-to-end verification mode,
with reusable backend support present**. The kt_direct backend can submit all
routes through `include_gpu_cached_routes`, and Qwen hybrid verify already owns
the required metadata and graph lifecycle. No Config/CLI path forces every
expert route to CPU, skips GPU GEMMs, reports all-CPU graph metadata, or enforces
the Qwen/backend/mode constraints. The integration wires those existing
primitives into one opt-in path and does not extend it to DeepSeek's different
shared-expert composition.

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

Commit-18 audit classification: **documentation partial and stale; runtime
complete**. The root README already introduces heterogeneous MoE execution,
self-speculation, predictive prefetch, a basic Python example, and the old
benchmark presets. It predates the unified file-driven configuration surface,
the complete DeepSeek/Qwen feature boundary, CACHED E1--E7 driver/plotter, and
commit 17's measured defaults; it also still labels dynamic K<=12 as the target
and fixed K=6 as a baseline. No runtime, configuration, benchmark, or experiment
entry point is missing. This item therefore updates only the root README,
documentation index, architecture wording, and chronological record to match
the already implemented and verified mainline.

Final broad regression found two stale assertions missed by earlier targeted
suites: the graph-bucket feature's old `kt_capture_bs` test did not include the
automatically unioned verify buckets, and a CACHED test relied on the former
implicit K12 suite default. Both implementation paths were already correct.
The assertions now state the current contracts; the first change was
autosquashed into commit 5 and the second was amended into commit 17. Commits
5--17 were consequently rewritten, their ledger hashes below were refreshed,
and the complete maintained suite was rerun after the rewrite.

## Chronological implementation ledger

| # | Commit | Feature and source | Actual acceptance | Detailed record |
|---:|---|---|---|---|
| 1 | `201eae3` | File-driven, model-aware configuration; integration implementation based on `3979ea5` interfaces | 27 config tests passed; Qwen one-round control/candidate both `26.959701 ms/token` with identical tokens | [`features/file_driven_config.md`](features/file_driven_config.md) |
| 2 | `6fefd94` | Complete DeepSeek-V2-Lite; original `5b13ac3` + `d16cece` combined | 93 affected tests passed; official greedy prefix and single-GPU heter/spec/graph/prefetch accepted; unified TPOT `23.576991 ms/token`. The final `22.119 ms/token +2%` gate remains a commit-17 obligation, not a claim of this feature commit | [`deepseek_v2_lite_adaptation.md`](deepseek_v2_lite_adaptation.md) |
| 3 | `8c05ade` | Explicit physical-layer slot allocation; `dynanmick@d1c6da6`, retained at `618b306` | 57 targeted and 77 affected tests passed | [`features/explicit_per_layer_slots.md`](features/explicit_per_layer_slots.md) |
| 4 | `a2f0174` | Complete dynanmick profiling toolchain; `d1c6da6` through retained `618b306` functionality | 132 tests + 3 subtests passed; nsys, torch trace, and metric smokes succeeded | [`features/dynanmick_profiling.md`](features/dynanmick_profiling.md) |
| 5 | `26fa6b7` | Verify graph bucket completion from `K` to `K+1`; unified integration implementation | 146 tests passed; graph fallback `11→0`, identical 32 tokens, TPOT `341.055030→64.099527 ms/token` in the deliberate under-covered A/B | [`features/verify_cuda_graph_bucket_completion.md`](features/verify_cuda_graph_bucket_completion.md) |
| 6 | `8b40dc5` | Persistent device scalar-copy publication; `d1c6da6`, retained at `618b306` | 51 tests passed, including CUDA nondefault-stream lifecycle and CPU/device state equivalence | [`features/device_lut_scalar_copy.md`](features/device_lut_scalar_copy.md) |
| 7 | `76b610a` | Batched deferred publication; `d1c6da6`, retained at `618b306` | 84 tests + 3 subtests passed; repeated eviction/remap and CPU/CUDA equivalence covered | [`features/batched_deferred_publication.md`](features/batched_deferred_publication.md) |
| 8 | `3b260ed` | Compact fixed-shape GPU routes; `d1c6da6`, retained at `618b306` | 117 tests passed; deterministic order, inactive-tail zeroing, exact numeric comparison, and CUDA Graph replay covered | [`features/compact_gpu_routes.md`](features/compact_gpu_routes.md) |
| 9 | `b7e259e` | Qwen all-CPU expert verification; `d1c6da6`, retained at `618b306` | 100 tests passed; kt_direct all-route submission, metadata/counters, and CUDA Graph replay covered | [`features/all_cpu_verify.md`](features/all_cpu_verify.md) |
| 10 | `835fc82` | Graph/metadata verify segment decoupling; partial-mainline gap from `d1c6da6`, retained at `618b306` | 115 tests passed; full-graph logical boundaries, metadata-sized host pools, round lifecycle, and retained segmented path covered | [`features/verify_segment_size_decoupling.md`](features/verify_segment_size_decoupling.md) |
| 11 | `7c0c1c9` | Post-replay verify submission scheduling; partial-mainline gap retained at `dynanmick@618b306` | 129 tests passed; retained pre-replay path, exact post-replay order, lock/round lifecycle, independent timing block, and real CUDA event drain covered | [`features/post_replay_verify_submission.md`](features/post_replay_verify_submission.md) |
| 12 | `cf21e08` | CACHED E1/E5 workflow; missing infrastructure from `exp/cached-eval-v2@45d0eae`, retained at `c4790f5` | 54 tests passed; six-rung and three-workload dry-runs passed; detached clean-resource A0 smoke completed and collector emitted the expected row | [`features/cached_e1_e5_workflow.md`](features/cached_e1_e5_workflow.md) |
| 13 | `c1ef804` | CACHED E6 sensitivity; missing workflow from `exp/cached-eval-v2@45d0eae`, retained at `c4790f5` | 62 tests passed; both full matrices passed dry-run; isolated parallel cache, fixed-K, and same-GPU dynamic smokes completed and collected | [`features/cached_e6_sensitivity.md`](features/cached_e6_sensitivity.md) |
| 14 | `f0fdf20` | CACHED E2--E4 mechanism analysis; partial-mainline gap from `exp/cached-eval-v2@45d0eae`, retained at `c4790f5` | 38 tests passed; fixture and real A5 smoke profile produced all six strict CSVs with explicit missing-field semantics | [`features/cached_e2_e4_analysis.md`](features/cached_e2_e4_analysis.md) |
| 15 | `aa49545` | CACHED E7 overhead analysis; partial-mainline gap from `exp/cached-eval-v2@45d0eae`, retained at `c4790f5` | 45 tests passed; actual online timers, missing coverage, current boundary comparison schema, failures, and a real profile smoke were validated | [`features/cached_e7_overhead.md`](features/cached_e7_overhead.md) |
| 16 | `36b88e4` | Complete CACHED driver and plotter; partial-mainline gap from `exp/cached-eval-v2@45d0eae`/`c4790f5` plus external archived plotters | 57 tests passed; full seven-phase dry-run, detached A0+A5-to-analysis/plot smoke, validated resume, and all eight PNG/PDF render paths passed | [`features/cached_driver_plotter.md`](features/cached_driver_plotter.md) |
| 17 | `4ce92da` | Fastest validated model defaults; existing B2/B4/B7a and fixed-K paths audited in place | 68 targeted tests passed; Qwen 24/24 at `26.602455 ms/token` with exact greedy control tokens; DeepSeek 1/1 at `21.544278 ms/token` with stable official greedy prefix | [`features/model_default_selection.md`](features/model_default_selection.md) |
| 18 | current feature commit | Unified-mainline README and documentation-index rewrite | 11 root and all index local paths passed; documented quick regression `56 passed`; both auto-profile CLI dumps and seven-phase CACHED dry-run passed; maintained suite `648 passed, 7 skipped, 8 deselected, 3 subtests passed` | [`../README.md`](../README.md) |

All experimental features in commits 3, 4, and 6--16 remain disabled in every
production/model profile and do not participate in production default
selection.

## Invalid-result cleanup ledger

No known invalid raw result remains for completed commits 1--18. The detailed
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
  invalid sources had already been deleted before valid reruns (commit 17); and
- a shell-quoted inline JSON validation command that stopped without producing
  an artifact, two broad/collection JUnits used only to identify the historical
  failure fingerprint, and one background attempt that ended before writing a
  JUnit or status. A final link check also found an old `_review.md` shorthand
  in the documentation index instead of the real
  `migration_design_review.md` path; it produced no result source and was
  corrected in place. The failed JUnits and zero-byte log/PID were moved to
  recoverable trash before the disconnect-safe final suite (commit 18).

After each correction, the invalid JUnit/result directories were removed and a
clean result was regenerated at the path cited by the feature document.

## Current continuation point

All 18 planned commits are complete. The branch remains
`integration/unified-mainline`; `main` was not updated or pushed. Final
evidence is under `results/unified_mainline_final_20260905/`: the maintained
suite has 648 passes, 7 skips, 8 explicitly deselected historical nodes, 3
passing subtests, and zero failures/errors. A clean-GPU broad comparison kept
the `3979ea5` count of 31 known errors and reduced known failures from 10 to 8;
no new failure fingerprint remains.
