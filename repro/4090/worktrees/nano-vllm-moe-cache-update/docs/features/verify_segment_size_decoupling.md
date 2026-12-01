# Verify graph and metadata segment-size decoupling

## Mainline audit, provenance, and boundary

The pre-implementation audit classified this feature as **partially present**.
The unified mainline already had segmented verify CUDA-graph capture/replay,
segment metadata enqueue, async host-buffer management, and segmented
dual-queue round completion. Those implementations are retained unchanged.

The missing full-graph metadata behavior originated in `dynanmick@d1c6da6`
and remains at `dynanmick@618b306` behind
`NANOVLLM_VERIFY_FULL_GRAPH_SEGMENT_METADATA` and
`NANOVLLM_VERIFY_FULL_GRAPH_METADATA_SEGMENT_SIZE`. The unified implementation
replaces those hidden environment switches with two engine fields and adds only
the missing integration around existing mainline mechanisms.

| Config field | Default | CLI | Meaning |
|---|---:|---|---|
| `verify_graph_segment_size_override` | `0` | `--verify-graph-segment-size-override` | Physical-layer graph segment size; zero preserves `verify_prefetch_segment_size` |
| `verify_metadata_segment_size` | `0` | `--verify-metadata-segment-size` | Independent logical metadata layer range; zero preserves graph boundaries |

The fields must be enabled together and are available to Qwen3 MoE and
DeepSeek-V2. All profiles leave both at zero. Python uses
`LLM(model, verify_graph_segment_size_override=48,
verify_metadata_segment_size=12, ...)`.

When the override produces one full-model graph and the logical metadata size
produces multiple ranges, graph replay occurs once and the existing metadata
offloader publishes each logical range afterward. Only the final logical range
is terminal. Host-buffer pool sizing uses the logical metadata segment count,
not the graph count, and the existing dual-queue `complete_verify_round`
lifecycle runs exactly once after the metadata ranges are queued. If the graph
still has multiple segments, the existing segmented path remains authoritative;
the full-graph helper does not duplicate its publication or round completion.

## Correctness validation

The affected-path run used a clean RTX 4090 exposed as logical GPU0 (physical
GPU1) and CPUs 0--31:

```bash
CUDA_VISIBLE_DEVICES=1 taskset -c 0-31 \
  /home/linke/miniconda3/envs/nano_moe_refactor/bin/python -m pytest -q \
  tests/test_verify_segment_size_decoupling.py \
  tests/test_verify_segment_graph.py tests/test_dual_queue_prefetch.py \
  tests/test_dynanmick_profiling.py tests/test_file_config.py \
  tests/test_eval_tpot_config.py \
  --junitxml=results/verify_segment_decoupling_20260831/targeted.xml
```

Actual result on 2026-08-31: `115 passed in 4.11s`. Coverage verifies one
48-layer graph with logical ranges `(0,12)`, `(12,24)`, `(24,36)`, `(36,48)`,
terminal status only on the fourth range, six host buffers for four ranges plus
the safety margin, and exactly one full-graph dual-queue round completion. A
24-layer graph override confirms that the existing two-segment path remains in
control and receives no duplicate full-graph enqueue. Config, engine CLI,
evaluation CLI, default-off behavior, paired-field validation, existing
segmented graph behavior, profiling, and dual-queue regressions pass together.

The valid ignored result is
`results/verify_segment_decoupling_20260831/targeted.xml`. No failed or invalid
result source was produced for this feature.

This opt-in experiment does not participate in production default selection,
has no TPOT-improvement requirement, and makes no performance claim.
