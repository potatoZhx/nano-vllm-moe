# File-driven engine configuration

## Provenance and boundary

This unified-mainline feature was authored from the `3979ea5` baseline.  It
replaces benchmark-local preset ownership with an engine-level schema while
preserving the flat `nanovllm.config.Config` runtime contract.

The public schema is `configs/options.toml`; model profiles live in
`configs/models/`, and opt-in experiment profiles live in
`configs/experiments/`.  `auto` selects exactly one model profile from the Hugging
Face `model_type` and validates its declared GPU requirements.  A deployment
whose visible hardware does not match must choose `generic` explicitly.

Resolution order is Python/CLI overrides, then an explicitly selected profile,
then the automatic model profile, then schema defaults.  Derived fields such as
the loaded Hugging Face config, EOS id, KV-block count, and mode flags are not
user options.

The Python entry point is `LLM(model, config="auto", **overrides)`.  The generic
CLI is available as `python -m nanovllm.config` or `nanovllm-config` after
installation.  It provides `--print-config-options`,
`--dump-effective-config[=PATH]` (TOML), and every non-derived Config field.  The old
`--optimized-config` spelling is accepted as an alias and is rejected when used
together with `--config`.

Both `dynanmick` and `cached` profiles are opt-in and keep all profiling or
experimental behavior disabled by default.  They do not participate in
production auto selection.

## Validation

Correctness command and result (2026-08-30):

```bash
/home/linke/miniconda3/envs/nano_moe_refactor/bin/python -m pytest -q \
  tests/test_file_config.py tests/test_mode_config.py tests/test_eval_tpot_config.py
```

Actual result: `27 passed in 2.95s`.  Config inspection output is written under the ignored
`results/unified_config/` directory when a path is passed to
`--dump-effective-config`.

The Qwen profile initially contains no override values by design; the schema
test proves every effective value equals the `3979ea5` dataclass default.
Production defaults are changed only by the later measured-default selection
commit.

During the first integration run, two legacy benchmark assumptions were found:
the benchmark passed derived mode/CPU flags as constructor kwargs, and its
transfer-aware model validator required one checkout-relative artifact path.
The resolver now accepts those historical derived inputs without exposing them
as schema options, while the validator accepts an explicit existing artifact.
One later preflight attempt also omitted a checkout-local reroute artifact.  All
four failed attempts stopped before requests ran; their empty result
directories and zero-byte logs were deleted after the command was corrected.

## Qwen performance equivalence

The control used the untouched `3979ea5` worktree; the candidate used this
feature worktree.  Both ran physical GPU2, `taskset --cpu-list 64-96`, the first
24 MMLU-Pro validation requests, seed `20260719`, 512 output tokens, and the
same `k12_transfer_step`/cache/slot/prefetch settings.  The candidate supplied
the same ignored reroute and verify-cost artifacts by absolute path because a
Git worktree does not share ignored `results/` files.

Control command:

```bash
cd /home/linke/nano-vllm-moe-refactor
REFACTOR_BASELINE_OUT_ROOT=results/unified_config_control_20260830 \
REFACTOR_DIST_PORT_BASE=38200 bash scripts/refactor_baseline.sh k12
```

The candidate was launched as the background systemd user unit
`nanovllm-unified-config-candidate.service` with the same arguments, port base
`38300`, and output root
`results/unified_config_candidate_20260830/k12_transfer_step_mmlu24`.  Its full
expanded command is preserved in `metadata.argv` inside `summary.json` and the
process log is `results/unified_config_candidate_20260830/run.log`.

Actual single-round result (2026-08-30):

| Run | Valid requests | TPOT mean | p50 | p90 |
|---|---:|---:|---:|---:|
| `3979ea5` control | 24/24 | 27.257141 ms/token | 27.057595 | 28.624256 |
| file-driven candidate | 24/24 | 27.433746 ms/token | 27.656121 | 29.665159 |

All 24 saved output-token sequences matched exactly.  The candidate delta is
`+0.648%` versus the same-run control and `+1.759%` versus the documented
`26.959701 ms/token` reference, both inside the 2% gate.  Because this commit
only adds a resolution layer and the Qwen model profile has no value overrides,
the decision is to retain the exact `3979ea5` defaults; no performance policy is
promoted here.
