# Dynanmick profiling toolchain

## Provenance and boundary

This feature ports the profiling work introduced by `dynanmick@d1c6da6` and
the fine-grained counters retained by the requested final revision
`dynanmick@618b306`.  The original monolithic implementation was adapted to
the unified `ProfilingMixin`, CUDA-graph mixins, and split prefetch runtimes.
The feature includes:

- balanced, exception-safe NVTX ranges around draft/verify forwards, graph
  dispatch and replay, prefetch boundaries, metadata publication, and LM-head
  work;
- an exception-safe CUDA profiler capture range and independent torch/nsys
  modes in `benchmarks/micro/verify_kt_direct_profile.py`;
- first-forward torch trace directories for the engine draft and verify paths;
- verify-length buckets with call count, average logical/execution token count,
  graph-hit rate, forward time, and MoE active/miss averages;
- detailed direct-publication, dual-queue submit, and segment-compute counters;
  and
- the statistics correction that sends `is_last_segment=is_last` for each
  segmented verify metadata publication instead of marking every segment as
  the last one.

The engine-level instrumentation is available for Qwen3 MoE and
DeepSeek-V2-Lite.  The micro profiler's Python per-layer probes are Qwen3
specific; its graph, torch, nsys, bucket, and runtime-counter paths work when
the Qwen layer probes are bypassed by CUDA graph replay.

Profiling is opt-in and does not change production model profiles.  The
`dynanmick` experiment profile also leaves `engine_profile`,
`spec_profile`, NVTX, and torch output directories disabled.  Fine prefetch
timers run only with `engine_profile=true` and
`perf_profile_level="detailed"`, or through the explicit compatibility
environment switch.

## Configuration

The file-driven engine schema exposes these fields and exact CLI spellings:

| Config field | Default | CLI |
|---|---:|---|
| `engine_profile` | `false` | `--engine-profile` |
| `engine_profile_cuda_sync` | `true` | `--engine-profile-cuda-sync` |
| `perf_profile_level` | `"basic"` | `--perf-profile-level` |
| `profile_nvtx_ranges` | `false` | `--profile-nvtx-ranges` |
| `draft_torch_profile_dir` | `""` | `--draft-torch-profile-dir` |
| `verify_torch_profile_dir` | `""` | `--verify-torch-profile-dir` |

NVTX and either torch directory require `engine_profile=true`.  Compatibility
environment entries remain registered for old scripts:
`NANOVLLM_NVTX_RANGES`, `NANOVLLM_PREFETCH_FINE_PROFILE`,
`NANOVLLM_DRAFT_TORCH_PROFILE_DIR`, and
`NANOVLLM_VERIFY_TORCH_PROFILE_DIR`.

The micro profiler additionally accepts `--cuda-profiler-range true`,
`--nvtx-ranges true`, and `--torch-profile-output PATH`.  nsys must use
`--capture-range=cudaProfilerApi --capture-range-end=stop`.  Torch and nsys
captures are deliberately run in separate processes because both subscribe to
CUPTI.

## Correctness validation

The final affected-path test used a clean RTX 4090 exposed as logical GPU0
(physical GPU1) and NUMA-local CPUs 0--31:

```bash
CUDA_VISIBLE_DEVICES=1 taskset -c 0-31 \
  /home/linke/miniconda3/envs/nano_moe_refactor/bin/python -m pytest -q \
  tests/test_dynanmick_profiling.py \
  tests/test_model_runner_spec_modes.py \
  tests/test_verify_segment_graph.py \
  tests/test_dual_queue_prefetch.py \
  tests/test_prefetch_runtime.py \
  tests/test_predictive_prefetch.py \
  tests/test_file_config.py tests/test_mode_config.py \
  --junitxml=results/dynanmick_profile_20260830/affected.xml
```

Actual result on 2026-08-30: `132 passed, 3 subtests passed in 3.84s`.
Coverage includes disabled-path no-op behavior, config/profile validation,
balanced NVTX ranges on success and exceptions, CUDA profiler stop on
exceptions, graph-only result return, snapshot baselines and deltas,
fine-counter collection, verify-length aggregation/reset, publish/submit/
segment metrics, and the `[False, True]` segmented metadata terminal flags.

`git diff --check` and Python compilation of every changed runtime, benchmark,
and test module also completed successfully.

## Real single-GPU smoke results

The functional captures used two clean RTX 4090s in parallel with disjoint,
NUMA-local CPU sets.  They ran as background systemd user services so terminal
disconnects could not terminate them:

- `nanovllm-dynanmick-nsys-smoke.service`: physical GPU2, CPUs 64--95,
  observed main PID 563852;
- `nanovllm-dynanmick-torch-smoke.service`: physical GPU3, CPUs 96--127,
  observed main PID 563861; and
- `nanovllm-dynanmick-metrics-smoke.service`: physical GPU2, CPUs 64--95,
  observed main PID 566481, run after the nsys service exited.

All three units ended with `Result=success`, `ExecMainStatus=0`; their process
logs are stored beside the artifacts.  The common workload was Qwen3-30B-A3B,
10 GPU expert slots per layer, kt_direct CPU fallback, dual-queue prefetch,
four 12-layer segments, fixed draft K=2, verify bucket 3, and 3 generated
tokens.  The ignored reroute artifact is
`results/reroute_impl_20260531/offline_profile_20260531_203257.safetensors`
(SHA-256
`7affd4b6d6aa6ab122b9311fe17c42a7ea072db3812929dfbd0ecbdae193e72e`).

The nsys service wrapped the profiler command as follows; the torch service
used the same benchmark arguments without nsys/CUDA profiler range and added
`--torch-profile-output .../torch_trace.json`:

```bash
CUDA_VISIBLE_DEVICES=2 taskset -c 64-95 \
  /usr/local/cuda-13.0/bin/nsys profile \
  --force-overwrite=true \
  --capture-range=cudaProfilerApi --capture-range-end=stop \
  --trace=cuda,nvtx,osrt \
  -o results/dynanmick_profile_20260830/nsys_smoke/nsys_trace \
  /home/linke/miniconda3/envs/nano_moe_refactor/bin/python \
  benchmarks/micro/verify_kt_direct_profile.py \
  --model-path /data1/models/Qwen3-30B-A3B \
  --cuda-profiler-range true --nvtx-ranges true \
  --output-len 3 --cache-ratio 0.078125 --max-draft-tokens 2 \
  --max-model-len 1024 --max-num-batched-tokens 1024 \
  --gpu-memory-utilization 0.99 --cpu-expert-pin-memory false \
  --kt-capture-bs 1,2,3,4 --prefetch-enabled true \
  --prefetch-runtime-kind dual_queue --dual-queue-segment-size 12 \
  --prefetch-staging-slots-per-layer 2 --verify-cuda-graph true \
  --verify-cuda-graph-bucket-steps 3 \
  --engine-profile-cuda-sync false --sync-layer-timing false
```

Actual artifact checks:

- nsys recorded a CUDA GPU Kernel Summary and an NVTX Range Summary including
  `nano:run_verify_total`, `nano:verify_segment_graph_total`, and all four
  `nano:verify_segment_graph_replay:<segment>` ranges;
- the torch Chrome trace contains 620,148 events: 58,757 kernel events,
  126,324 CUDA-runtime events, and 14,794 GPU memcpy events;
- verify-length buckets recorded one length-1 call and two length-2 calls,
  each with graph-hit rate `1.0`;
- the measured metrics run recorded prefetch deltas
  submit/completed/consumed = `64/64/29`;
- detailed metrics recorded 30 publication calls, 12 verify-submit calls with
  159 submitted experts, 8 draft segment samples, and 12 verify segment
  samples; and
- no log contains a traceback, CUDA error, assertion, CUPTI conflict, or
  mapping error.

Valid ignored outputs are:

- `results/dynanmick_profile_20260830/affected.xml`;
- `results/dynanmick_profile_20260830/nsys_smoke/nsys_trace.nsys-rep`, its
  stats-export `nsys_trace.sqlite`, and `run.log`;
- `results/dynanmick_profile_20260830/torch_smoke/torch_trace.json` and
  `run.log`; and
- `results/dynanmick_profile_20260830/metrics_smoke/profile.json` and
  `run.log`.

## Invalid-result cleanup record

No invalid raw artifact remains under the result directory.  During
integration, the following issues were corrected and their source files were
deleted after successful revalidation:

- a combined torch+nsys run caused competing CUPTI subscribers and produced an
  incomplete torch CUDA profile;
- two command attempts used boolean switches without their required explicit
  `true` value, and one used outdated option names;
- one attempt referenced a nonexistent JSON reroute artifact instead of the
  valid safetensors artifact;
- the first graph-only profiler path wrote JSON and then fell through into
  Python-layer analysis; it now returns immediately and has a regression test;
- early result JSON had only one prefetch snapshot and then omitted the
  prefetch-runtime-owned fine counters; baseline snapshots and runtime merging
  now have regression tests, and the misleading JSON files were removed while
  their independently valid traces were retained;
- the first new-test JUnit contained two fixture assertion errors and was
  deleted after the fixtures were corrected;
- an affected test run accidentally exposed externally occupied GPU0 and hit a
  nonblocking metadata timing race; a CPU-only retry then correctly failed the
  `auto` profile hardware requirement.  Both invalid JUnit files were deleted
  before the clean GPU1 run above; and
- the earlier targeted JUnit was removed after later profiler fixes made it
  stale relative to the final source.

This is a diagnostic/profile feature and is excluded from production default
selection.  It has no TPOT-improvement requirement and makes no performance
claim.
