# Verify CUDA-graph bucket completion

## Provenance and boundary

The off-by-one constraint originated in the reject-only benchmark guard and
performance analysis already present on
`opt/single-weight-port-4090@3979ea5`: a speculative verify call contains the
accepted draft prefix plus the target model's next token, so fixed draft limit
`K` requires a graph bucket of at least `K + 1`.  This unified-mainline feature
promotes that local guard into the engine configuration contract.  It is an
integration implementation rather than a cherry-pick of a later standalone
source commit.

When speculative inference and verify CUDA graphs are enabled, the engine now
normalizes the configured list and adds exactly `max_draft_tokens + 1`.  The
same effective list is used by graph capture, persistent kt_direct host-buffer
sizes, the generic config dump, evaluation metadata, and the micro profiler.
It works for Qwen3 MoE and DeepSeek-V2-Lite and covers both fixed and dynamic
draft policies because the latter's configured maximum is the upper bound.

The new public field is:

| Config field | Default | CLI | Meaning |
|---|---:|---|---|
| `verify_cuda_graph_auto_complete` | `true` | `--verify-cuda-graph-auto-complete` | Add `max_draft_tokens + 1` to the effective verify buckets |

Python uses
`LLM(model, verify_cuda_graph_auto_complete=True, ...)`.  Setting the field to
`false` preserves the explicit list and is intended for controlled fallback
experiments.  The list must still be non-empty and contain only positive
integers.  Duplicate or unsorted entries are normalized.

For batch size one, automatic completion guarantees every logical verify
length through `K + 1` selects a captured bucket.  A packed multi-request
verify may need `batch_size * (K + 1)` rows; the evaluation benchmark continues
to require that total bucket explicitly instead of silently allocating a
potentially large graph.  Its metadata records both requested and effective
lists.  `--dump-effective-config` likewise writes the derived effective list
and labels its source with `+derived:max_draft_tokens`.

Native engine profiles report:

- `verify_cuda_graph_effective_buckets`;
- `verify_cuda_graph_required_bucket`;
- `verify_cuda_graph_auto_complete`;
- `verify_graph_hit_count` and `verify_graph_fallback_count`; and
- `verify_graph_hit_rate`.

The micro profiler keeps the source-compatible
`--auto-extend-verify-cuda-graph-buckets` spelling and maps it to the engine
field.

## Correctness validation

The final affected-path run used a clean RTX 4090 exposed as logical GPU0
(physical GPU1) and CPUs 0--31:

```bash
CUDA_VISIBLE_DEVICES=1 taskset -c 0-31 \
  /home/linke/miniconda3/envs/nano_moe_refactor/bin/python -m pytest -q \
  tests/test_verify_bucket_completion.py \
  tests/test_file_config.py tests/test_eval_tpot_config.py \
  tests/test_dynanmick_profiling.py \
  tests/test_model_runner_spec_modes.py \
  tests/test_verify_cuda_graph_kt_hybrid.py \
  tests/test_verify_segment_graph.py \
  tests/test_bench_eval_workload_tpot.py \
  --junitxml=results/verify_bucket_completion_20260830/targeted.xml
```

Actual result on 2026-08-30: `146 passed in 4.14s`.  Coverage includes fixed
K completion, all dynamic logical lengths from 1 through `K + 1`, graph-off
behavior, explicit completion disablement, explicit packed-batch coverage, empty/non-integer/
non-positive lists, effective config serialization, kt buffer union, profile
hit-rate reporting, and both benchmark entry points.  `git diff --check` and
Python compilation of every changed runtime, benchmark, and test module also
completed successfully.

The unfiltered historical suite cannot complete because two tests import
files removed before `3979ea5`.  A collection-only comparison reproduced the
same two missing modules in both worktrees.  Excluding those two collection
blockers, the exact broad-run fingerprints were:

| Worktree | Passed | Failed | Errors | Skipped |
|---|---:|---:|---:|---:|
| `3979ea5` | 479 | 11 | 31 | 7 |
| unified line with this feature | 544 | 9 | 31 | 7 |

The 31-error set is the same removed `examples/` and legacy benchmark-script
debt.  The unified line introduces no failure and has removed two baseline
failures.  Because neither broad run is a clean result, no broad-run JUnit is
retained.

## Real single-GPU A/B

The control and candidate ran sequentially on the same clean physical RTX
4090 GPU2 and the same isolated NUMA1 CPU set 64--95.  Both were background
systemd user services so terminal disconnects could not terminate them:

- control `nanovllm-verify-bucket-control-v2.service`, PID 583161;
- candidate `nanovllm-verify-bucket-candidate-v2.service`, PID 584171.

Both services ended with `Result=success` and `ExecMainStatus=0`.  The only
runtime difference was `--verify-cuda-graph-auto-complete false` versus
`true`.  The common command body was:

```bash
CUDA_VISIBLE_DEVICES=2 taskset -c 64-95 \
  /home/linke/miniconda3/envs/nano_moe_refactor/bin/python \
  scripts/bench_eval_workload_tpot.py \
  --model-path /data1/models/Qwen3-30B-A3B \
  --output-dir results/verify_bucket_completion_20260830/$OUT \
  --optimized-config none --request-mode per_layer_slots --num-samples 1 \
  --allocation-modes uniform --slots-per-layer 10 \
  --output-lens 32 --cache-ratios 0.078125 \
  --max-draft-tokens-values 4 --segment-sizes 48 \
  --inference-mode spec --spec-enable-prefetch false \
  --enforce-eager false --draft-cuda-graph-enabled true \
  --verify-cuda-graph true --verify-cuda-graph-bucket-steps 4 \
  --verify-cuda-graph-auto-complete $AUTO \
  --repeats 1 --cache-strategy lru --draft-reroute-policy round_robin \
  --temperature 0 --acceptance-strategy greedy \
  --acceptance-predictor-enabled false --draft-stop-policy none \
  --cpu-expert-pin-memory false --kt-num-threads 16 \
  --kt-threadpool-count 1 --kt-direct-backend avx2_bf16 \
  --kt-single-weight true --kt-numa-nodes 1 --kt-capture-bs 1,2,4 \
  --max-num-batched-tokens 1024 --warmup-model-tokens 1024 \
  --batch-size 1 --max-model-len 1024 --gpu-memory-utilization 0.99 \
  --seed 0 --decode-driver generate \
  --reset-profile-after-warmup true --reset-profile-before-request true \
  --reset-seed-after-warmup true --collect-profile true \
  --engine-profile true --engine-profile-cuda-sync false \
  --skip-existing false --fail-fast true \
  --fail-on-output-validation-error true --save-profile-json true \
  --save-token-ids true --save-text true
```

Actual single-round results:

| Run | Requested / effective buckets | Graph hit / fallback | Length-5 graph hit | TPOT |
|---|---|---:|---:|---:|
| explicit control | `[4]` / `[4]` | 3 / 11 | 0/11 | 341.055030 ms/token |
| auto-complete candidate | `[4]` / `[4, 5]` | 14 / 0 | 11/11 | 64.099527 ms/token |

The candidate eliminated all graph fallback and reduced TPOT by `81.206%` in
this deliberately under-covered control experiment.  Both requests produced
32 valid tokens, no output-validation error, and exactly the same token list
and digest
`ac6a542729283a61a3819b3498d72cc4a2171699906a15184d23d0ad98ed68e0`.
There was no traceback, CUDA assertion, mapping error, or abnormal service
status.  The measured result supports keeping automatic completion enabled by
default; no production model profile value otherwise changes in this commit.

Valid ignored outputs are under:

- `results/verify_bucket_completion_20260830/control_v2/`;
- `results/verify_bucket_completion_20260830/candidate_v2/`; and
- `results/verify_bucket_completion_20260830/targeted.xml`.

## Invalid-result cleanup record

No invalid raw result remains in the feature result directory.  The process
record is retained here instead:

- the first unfiltered suite stopped at the two baseline collection imports;
  its invalid `full.xml` was deleted;
- the broad run excluding those blockers intentionally exposed the historical
  failure fingerprint; its non-clean JUnit was deleted after comparison with
  `3979ea5`; and
- the first 64-token A/B matched for the first 63 tokens but diverged at the
  final output-limit token (`88646` versus `14719`).  It was rejected as
  semantic evidence.  After the fully equal 32-token rerun above succeeded,
  both old control/candidate directories, including logs, JSON, CSV, Markdown,
  and profile files, were permanently deleted with exact-path removal.
