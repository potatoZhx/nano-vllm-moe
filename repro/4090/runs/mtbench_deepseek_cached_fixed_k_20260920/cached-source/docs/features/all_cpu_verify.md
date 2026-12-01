# All-CPU expert verification

## Provenance and boundary

This feature ports the force-all-CPU verify path introduced by
`dynanmick@d1c6da6` and retained at `dynanmick@618b306`.  The original
`NANOVLLM_VERIFY_ALL_CPU_EXPERTS` environment switch is replaced by the
file-driven `verify_all_cpu_experts` option.

The mode is limited to Qwen3 MoE speculative verify with CUDA Graph and the
kt_direct backend.  Every selected top-k id, including GPU-cached experts, is
submitted to kt_direct by using its `include_gpu_cached_routes=True` contract;
the GPU expert GEMMs are skipped.  Runtime metadata marks every route as a CPU
route, graph-resident route counters report all routes as CPU/active, and the
returned CPU result preserves the input device and dtype.  This is exact
execution, not rerouting.  It is mutually exclusive with compact GPU routes.

| Config field | Default | CLI | Models |
|---|---:|---|---|
| `verify_all_cpu_experts` | `false` | `--verify-all-cpu-experts` | Qwen3 MoE only |

Python uses `LLM(model, verify_all_cpu_experts=True, ...)`.  Enabling it also
requires `inference_mode="spec"`, `cpu_expert_backend="kt_direct"`,
`spec_verify_miss_policy="cpu"`, and `verify_cuda_graph=true`.  All shipped
profiles, including `dynanmick`, keep it disabled.  DeepSeek-V2 is rejected
because its shared-expert composition is outside the source experiment.

## Correctness validation

The final affected-path run used a clean RTX 4090 exposed as logical GPU0
(physical GPU1) and CPUs 0--31:

```bash
CUDA_VISIBLE_DEVICES=1 taskset -c 0-31 \
  /home/linke/miniconda3/envs/nano_moe_refactor/bin/python -m pytest -q \
  tests/test_all_cpu_verify.py tests/test_compact_gpu_routes.py \
  tests/test_kt_direct_backend.py tests/test_verify_cuda_graph_kt_hybrid.py \
  tests/test_model_runner_spec_modes.py tests/test_file_config.py \
  tests/test_eval_tpot_config.py \
  --junitxml=results/all_cpu_verify_20260831/targeted.xml
```

Actual result on 2026-08-31: `100 passed in 4.47s`.  Tests verify that cached
and uncached top-k ids are all submitted through the kt_direct all-route API,
metadata contains an all-true CPU mask, CPU/active counters equal the full
route count, the output is numerically identical to the backend result, and
the path captures and replays in a real CUDA Graph.  Config/CLI/evaluation
wiring, default-off behavior, Qwen applicability, required backend/mode/graph
constraints, and compact-route exclusion are also covered.

The valid ignored result is
`results/all_cpu_verify_20260831/targeted.xml`.

The first JUnit was invalid because evaluation preflight initially tried to
read backend and miss-policy CLI fields that the benchmark intentionally fixes
inside its LLM kwargs.  The check was aligned with the real interface and the
failed JUnit source was deleted before the clean run.  No erroneous result
source remains; only this process record is versioned.

This opt-in experiment does not participate in production default selection,
has no TPOT-improvement requirement, and makes no performance claim.
