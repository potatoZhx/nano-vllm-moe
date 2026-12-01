# Post-replay verify prefetch submission

## Mainline audit, provenance, and boundary

The pre-implementation audit classified this feature as **partially present**.
The unified mainline already had dual-queue segment-start publication,
pre-replay verify submission, `_prefetch_runtime_lock`, CUDA-event segment
timing and polling, and a separate non-dual-queue boundary worker. Those
mechanisms remain authoritative.

The two missing controls were present at `dynanmick@618b306` as the environment
switches `NANOVLLM_DUAL_QUEUE_VERIFY_SUBMIT_AFTER_REPLAY` and
`NANOVLLM_DUAL_QUEUE_TIMING_BLOCK`. The unified implementation exposes them as
file-driven engine options and adds only the missing scheduling branch. It does
not restore the withdrawn dual-queue async-submit implementation. The existing
non-dual-queue async boundary worker is unrelated and remains unchanged.

| Config field | Default | CLI | Meaning |
|---|---:|---|---|
| `dual_queue_verify_submit_after_replay` | `false` | `--dual-queue-verify-submit-after-replay` | Submit the next verify segment after the current graph replay has been enqueued |
| `dual_queue_timing_block` | `false` | `--dual-queue-timing-block` | Make profile collection wait for outstanding dual-queue segment timing events |

Both fields are available through generic, Qwen3 MoE, and DeepSeek-V2 config
resolution, but enabling either requires `prefetch_runtime_kind="dual_queue"`.
All base, model, and experiment profiles leave them disabled; the `dynanmick`
profile records explicit `false` values. Python uses
`LLM(model, dual_queue_verify_submit_after_replay=True, ...)`.

When post-replay submission is enabled, each segment follows this host ordering:

1. publish the current segment's ready state under the runtime lock;
2. enqueue the current CUDA Graph replay;
3. close its CUDA timing event pair;
4. submit the next segment under the same runtime lock; and
5. poll completed timing pairs without blocking.

The final segment wraps its target to segment zero exactly as the retained
pre-replay path does, and `complete_verify_round` still runs once after all
segments. The post-replay submit metric excludes lock-acquisition wait and
measures the runtime call itself. `dual_queue_timing_block` affects only timing
event collection: pending metadata publication retains its independent
nonblocking dual-queue lifecycle unless profile reset already requires a drain.

## Correctness validation

The final affected-path run used a clean RTX 4090 exposed as logical GPU0
(physical GPU1) and CPUs 32--63. GPU0 was occupied by an unrelated process
bound to CPUs 0--31, so neither GPU nor CPU resources overlapped:

```bash
CUDA_VISIBLE_DEVICES=1 taskset -c 32-63 \
  /home/linke/miniconda3/envs/nano_moe_refactor/bin/python -m pytest -q \
  tests/test_post_replay_verify_submission.py tests/test_file_config.py \
  tests/test_config_predictive_prefetch.py tests/test_verify_segment_graph.py \
  tests/test_verify_segment_size_decoupling.py \
  tests/test_dynanmick_profiling.py tests/test_dual_queue_prefetch.py \
  tests/test_transfer_aware_cost_model.py \
  --junitxml=results/post_replay_verify_submission_20260831/targeted.xml
```

Actual result on 2026-08-31: `129 passed in 3.99s`. Coverage verifies the exact
post-replay ordering for two segments, the retained pre-replay order while
disabled, wraparound target order `(1, 0)`, one round completion, lock-scoped
submissions, nonblocking per-segment timing polls, blocking/reset/non-dual timing
policy, and independence from metadata blocking. A real CUDA event pair was
recorded on the clean GPU, synchronized, converted to a runtime compute sample,
and removed from the pending lifecycle. Schema/flat `Config`/CLI correspondence,
defaults, invalid non-dual combinations, segmented graph regressions, profiling,
and the dual-queue runtime suite pass together.

The valid ignored machine-readable result is
`results/post_replay_verify_submission_20260831/targeted.xml`.

## Invalid-result cleanup record

Two intermediate result sources were deleted:

- `affected_cpu.xml` mixed `CUDA_VISIBLE_DEVICES=''` with an auto-profile test,
  included a pre-existing kt-capture bucket assertion and tests that still point
  at an archived benchmark path; it produced 148 passes, one skip, two failures,
  and nine collection errors and was not valid acceptance evidence.
- The first replacement `targeted.xml` was run while all GPUs were occupied. A
  pre-existing `wait=False` D2H test observed its documented not-ready `None`
  result, producing one failure. That source was deleted, and the exact test
  passed in the clean-resource final run above.

No erroneous or superseded raw result source remains. Only this process record
is versioned.

This opt-in experiment does not participate in production default selection,
has no TPOT-improvement requirement, and makes no performance claim.
