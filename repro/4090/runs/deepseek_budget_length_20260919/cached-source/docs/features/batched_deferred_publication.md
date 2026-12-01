# Batched deferred cache publication

## Provenance and boundary

This feature ports the batched publication path introduced by
`dynanmick@d1c6da6` and retained at the requested final source revision
`dynanmick@618b306`.  The source selected the path with
`NANOVLLM_BATCH_DEFERRED_PUBLISH`; the unified mainline exposes it through the
file-driven engine configuration.

For ready direct-active tickets that use deferred publication, host mappings
are committed in the original ticket iteration order.  Successful updates are
grouped by physical layer, and each layer then receives one vectorized device
publication.  The device values are derived from the final host state of every
affected slot and expert, rather than from intermediate ticket values.  This
preserves the exact final slot-to-expert LUT, expert-to-slot LUT, cached mask,
host dictionaries, host mask, and pending state even when one layer evicts a
slot repeatedly or an expert is evicted and mapped again in the same batch.
Non-deferred sources retain their existing immediate path; an empty ready set
does not issue a device update.  The tensor-indexed implementation also works
on CPU as the supported fallback.

The public option is:

| Config field | Default | CLI | Models |
|---|---:|---|---|
| `batch_deferred_publish` | `false` | `--batch-deferred-publish` | Qwen3 MoE and DeepSeek-V2 |

Python uses `LLM(model, batch_deferred_publish=True, ...)`.  The generic,
model, and `dynanmick` experiment profiles leave it disabled.  Batched
publication, `device_lut_scalar_copy`, and `fused_cache_lut_updates` are three
alternative device-publication modes; Config resolution and evaluation
preflight reject any combination of more than one.

## Correctness validation

The affected-path run used a clean RTX 4090 exposed as logical GPU0 (physical
GPU1) and CPUs 0--31:

```bash
CUDA_VISIBLE_DEVICES=1 taskset -c 0-31 \
  /home/linke/miniconda3/envs/nano_moe_refactor/bin/python -m pytest -q \
  tests/test_batched_deferred_publication.py \
  tests/test_device_lut_scalar_copy.py tests/test_prefetch_runtime.py \
  tests/test_dual_queue_prefetch.py tests/test_expert_cache_staging.py \
  tests/test_cache_lut.py tests/test_file_config.py \
  tests/test_eval_tpot_config.py \
  --junitxml=results/batched_deferred_publication_20260831/targeted.xml
```

Actual result on 2026-08-31: `84 passed, 3 subtests passed in 3.26s`
(87 successful JUnit cases).  The state-equivalence sequence evicts the same
slot twice and then remaps an expert that was evicted earlier in the batch.  It
runs against both sequential per-ticket publication and batched publication on
CPU and CUDA.  Runtime coverage verifies one apply call per ready layer, no
apply call and no state change when no ticket is ready, config/engine CLI/
evaluation propagation, default-off profiles, and conflicts with both other
publication modes.

The valid ignored machine-readable result is
`results/batched_deferred_publication_20260831/targeted.xml`.

No failed or otherwise invalid result source was produced for this feature, so
there is no cleanup artifact to retain.  This opt-in experiment does not
participate in production default selection, has no TPOT-improvement
requirement, and makes no performance claim.
