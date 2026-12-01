# Compact GPU-route execution

## Provenance and boundary

This feature ports the verify compact-route experiment introduced by
`dynanmick@d1c6da6` and retained at the requested final source revision
`dynanmick@618b306`.  The source used
`NANOVLLM_VERIFY_COMPACT_GPU_ROUTES`; the unified mainline replaces that hidden
environment switch with a file-driven engine option.

The feature applies only to Qwen3 MoE's kt_direct hybrid verify path.  A graph
bucket still carries one route entry for every `token × top-k` position, so
captured tensor shapes never depend on the number of cache hits.  Stable
two-stage sorting groups active cached routes by GPU slot and original route
index, then moves every inactive CPU route to a deterministic tail.  Per-slot
`m_sizes` counts only the active prefix.  Because the fused kernels need not
write the inactive tail, both the gate-up intermediate and down-projection
output are explicitly zeroed there before weighted route accumulation.  This
prevents stale or undefined tail values, including NaNs, from entering the
result.  CPU miss routes and runtime metadata retain their original route
positions.

The public option is:

| Config field | Default | CLI | Models |
|---|---:|---|---|
| `verify_compact_gpu_routes` | `false` | `--verify-compact-gpu-routes` | Qwen3 MoE only |

Python uses `LLM(model, verify_compact_gpu_routes=True, ...)`.  Generic, model,
and `dynanmick` experiment profiles leave it disabled.  Enabling it for
DeepSeek-V2 is rejected by model-applicability validation because that model's
shared-expert verify composition was not part of the source experiment.

## Correctness validation

The final affected-path run used a clean RTX 4090 exposed as logical GPU0
(physical GPU1) and CPUs 0--31:

```bash
CUDA_VISIBLE_DEVICES=1 taskset -c 0-31 \
  /home/linke/miniconda3/envs/nano_moe_refactor/bin/python -m pytest -q \
  tests/test_compact_gpu_routes.py \
  tests/test_verify_cuda_graph_kt_hybrid.py \
  tests/test_model_runner_spec_modes.py tests/test_verify_segment_graph.py \
  tests/test_file_config.py tests/test_eval_tpot_config.py \
  --junitxml=results/compact_gpu_routes_20260831/targeted.xml
```

Actual result on 2026-08-31: `117 passed in 4.17s`.  Coverage verifies the
fixed six-route shape with four active routes, exact stable order
`[2, 5, 0, 4, 1, 3]`, active-only slot sizes `[2, 2]`, explicit zeroing of a
simulated NaN inactive tail, and exact numerical equality against full
route-major accumulation.  The disabled path retains the prior full-route
group sizes and ordering.  The enabled plan is also captured and replayed by a
real CUDA Graph, and model wiring propagates the option to every Qwen MoE
block.  Schema, engine CLI, evaluation CLI, default-off behavior, and the
DeepSeek applicability error are covered in the same run.

The valid ignored machine-readable result is
`results/compact_gpu_routes_20260831/targeted.xml`.

## Invalid-result cleanup record

The first affected-path JUnit contained one failed test because its regex
expected the phrase `only applies` while the unified applicability validator
correctly reports `does not apply`.  The assertion was corrected and the
failed JUnit source was deleted before the clean run above.  No erroneous
result source remains; only this process record is versioned.

This opt-in experiment does not participate in production default selection,
has no TPOT-improvement requirement, and makes no performance claim.
