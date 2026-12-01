# Explicit per-layer expert slot allocation

## Provenance and boundary

This feature ports the per-layer list introduced by `dynanmick@d1c6da6`
(`profiles`) and retained at the requested final source revision
`dynanmick@618b306`.  The source implementation supplied the Config field and
loader lookup.  The unified implementation completes its public CLI/config
schema, benchmark wiring, capacity checks, compile-shape constraints, tests,
and documentation in the same feature commit.

`heterogeneous_slots_per_layer_list` is an optional list indexed by physical
hidden-layer number.  It applies to Qwen3 MoE and DeepSeek-V2.  The list is
empty by default, so production model profiles and existing scalar or
profile-weighted allocation are unchanged.  Selecting the opt-in `dynanmick`
profile also leaves the list empty.

When supplied, the list has these rules:

- it contains exactly one integer for every physical hidden layer;
- a positive entry is that layer's active GPU expert-slot capacity;
- `0` means all routed experts for an MoE layer;
- a non-MoE entry is ignored (therefore DeepSeek-V2-Lite's dense physical layer
  0 still occupies list index 0);
- explicit allocation cannot be combined with `profile_weighted` allocation;
- no entry may exceed the model's routed-expert count or the actually loaded
  expert pool; and
- the number of different effective capacities across MoE layers may not
  exceed `heterogeneous_slot_buckets` (2--4), bounding the distinct compiled
  fused-MoE shapes.

The engine CLI spelling is
`--heterogeneous-slots-per-layer-list 32,36,...`; the evaluation benchmark also
accepts the shorter compatibility spelling `--slots-per-layer-list`.  Python
uses `LLM(model, heterogeneous_slots_per_layer_list=[...])`.  The explicit list
takes precedence over `heterogeneous_slots_per_layer`; an empty list preserves
the old scalar/profile behavior.

## Correctness validation

Validation command and actual result on 2026-08-30:

```bash
/home/linke/miniconda3/envs/nano_moe_refactor/bin/python -m pytest -q \
  tests/test_slot_allocation.py tests/test_file_config.py \
  tests/test_eval_tpot_config.py \
  --junitxml=results/per_layer_slots_20260830/targeted.xml
```

Actual result: `57 passed in 2.96s`.  Coverage includes Qwen and DeepSeek
physical-layer indexing, the DeepSeek dense-first-layer boundary, generic CLI
and benchmark CLI parsing, scalar-list precedence, zero/full-capacity
resolution, invalid lengths and values, routed/loaded expert capacity failures,
profile-allocation conflict, and compiled-bucket overflow.

A broader affected-path run added `tests/test_draft_reroute_profile.py`,
`tests/test_deepseek_v2_support.py`, and `tests/test_mode_config.py`; its actual
result was `77 passed in 4.06s`, recorded at
`results/per_layer_slots_20260830/affected.xml`.

The valid machine-readable result is
`results/per_layer_slots_20260830/targeted.xml` (ignored by Git).  The first
test invocation exposed a missing `pytest` import in the newly added benchmark
test itself: 56 tests passed and that one test failed before reaching its
feature assertion.  The import was corrected and the invalid JUnit source file
was deleted before the clean result above was generated; only this process
record remains in versioned documentation.

This is an opt-in experimental cache-layout feature.  It does not participate
in production default selection, and no TPOT claim or performance gate applies
to this commit.
