# Device scalar-copy cache publication

## Provenance and boundary

This feature ports the persistent device-scalar publication path introduced by
`dynanmick@d1c6da6` and retained at the requested final source revision
`dynanmick@618b306`.  The source selected it through
`NANOVLLM_DEVICE_LUT_SCALAR_COPY`; the unified mainline promotes that behavior
to the file-driven engine configuration instead of preserving a hidden
environment default.

The mode affects deferred active-slot publication only.  It preallocates
persistent device tensors for every expert id, every slot id, `-1`, and the
boolean true/false values.  A deferred commit updates the slot-to-expert LUT,
expert-to-slot LUT, and cached-expert mask with one-element device-to-device
copies from those tensors.  Keeping the source tensors alive for the entire
cache lifetime makes the nonblocking copies safe on a nondefault CUDA stream.
Host dictionaries, host masks, generation checks, eviction order, and expert
weight copies are unchanged.

The public option is:

| Config field | Default | CLI | Models |
|---|---:|---|---|
| `device_lut_scalar_copy` | `false` | `--device-lut-scalar-copy` | Qwen3 MoE and DeepSeek-V2 |

Python uses `LLM(model, device_lut_scalar_copy=True, ...)`.  The generic,
model, and `dynanmick` experiment profiles all leave it disabled.  It is
mutually exclusive with `fused_cache_lut_updates`: both replace the same
deferred device-LUT publication operation, so the engine config resolver,
evaluation preflight, and cache constructor all reject enabling both.

## Correctness validation

The final affected-path run used a clean RTX 4090 exposed as logical GPU0
(physical GPU1) and CPUs 0--31:

```bash
CUDA_VISIBLE_DEVICES=1 taskset -c 0-31 \
  /home/linke/miniconda3/envs/nano_moe_refactor/bin/python -m pytest -q \
  tests/test_device_lut_scalar_copy.py \
  tests/test_expert_cache_staging.py tests/test_cache_lut.py \
  tests/test_draft_reroute_profile.py tests/test_file_config.py \
  tests/test_eval_tpot_config.py \
  --junitxml=results/device_lut_scalar_copy_20260830/targeted.xml
```

Actual result on 2026-08-31: `51 passed in 3.16s`.  The CUDA lifecycle test
publishes two successive evictions on a nondefault stream, synchronizes only
through recorded events, confirms that all persistent source pointers remain
stable, and compares the final host/device mapping and cached mask against the
legacy scalar-assignment path.  The CPU fallback runs the same state-equivalence
sequence.  The remaining tests cover Config, engine CLI, evaluation CLI and
LLM-kwargs propagation, loader propagation, default-off behavior, and all
three mutual-exclusion enforcement points.

The valid ignored machine-readable result is
`results/device_lut_scalar_copy_20260830/targeted.xml`.

## Invalid-result cleanup record

The first targeted invocation imported `build_cases` from the evaluation
config module instead of its actual `cases` module and stopped during test
collection.  The import was corrected and that invalid JUnit source file was
deleted before the clean run above.  No erroneous result source from that run
remains; only this process record is versioned.

This is an opt-in experimental cache-publication feature.  It does not
participate in production default selection, has no TPOT-improvement
requirement, and makes no performance claim.
