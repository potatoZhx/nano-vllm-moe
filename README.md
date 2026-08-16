# nano-vllm-moe

A research inference engine for **MoE expert offloading + self-speculative decoding**, forked from [nano-vllm](https://github.com/GeeeekExplorer/nano-vllm). Primary target: Qwen3-30B-A3B class models on a single consumer GPU with CPU expert execution (KTransformers CPUInfer direct binding).

The upstream nano-vllm serving core (continuous batching, paged KV cache with prefix caching, tensor parallelism, CUDA graphs) is preserved; this fork adds:

* **Heterogeneous MoE execution** — all experts live in CPU memory; per-layer GPU slot caches hold the hot subset (`nanovllm/expert/`), misses execute on CPU via the `kt_direct` backend and merge deterministically with the GPU grouped-GEMM path (`nanovllm/layers/fuse_moe/`).
* **Self-speculative decoding** — the target model drafts its own tokens with expert-reroute policies; a TPOT-driven dynamic stop policy (`transfer_aware_step`) decides when to verify; acceptance uses `standard_sampling` (`nanovllm/engine/speculative/`).
* **Predictive expert prefetching** — runtime routing metadata feeds per-segment candidate indexes that prefetch experts across PCIe ahead of draft/verify segment boundaries (`nanovllm/expert/prefetcher.py`).

See `docs/architecture.md` for the full architecture walkthrough and `docs/config_inventory_and_deprecation.md` for the status of every configuration knob (kept / deprecated-experimental).

## Installation

```bash
pip install -e .          # runtime package: nanovllm
```

CPU expert execution with the `kt_direct` backend additionally requires KTransformers' `kt_kernel` / `cpuinfer_ext` (see `patches/` for the single-weight patch used by the `kt_single_weight` mode).

## Quick Start

Mirrors vLLM's offline API (see `example.py`):

```python
from nanovllm import LLM, SamplingParams
llm = LLM("/PATH/TO/Qwen3-30B-A3B", enforce_eager=True, tensor_parallel_size=1)
sampling_params = SamplingParams(temperature=0.6, max_tokens=256)
outputs = llm.generate(["Introduce MoE inference."], sampling_params)
print(outputs[0]["text"])
```

`inference_mode` selects the execution path: `standard` (dense GPU), `heter` (offloaded MoE), `spec` (offloaded MoE + self-speculative decoding; the benchmarked mainline).

## TPOT Benchmarks

Two reference configurations drive evaluation (`scripts/run_eval_workload_tpot_suite.py`):

| Path | Preset | Meaning |
|---|---|---|
| `k6_vpb4` | `k6_decode` | fixed K=6 draft, no stop policy — baseline |
| `k12_transfer_step` | `k12_transfer_step` | K=12 + transfer-aware dynamic stop + v3 verify cost model + acceptance predictor — target strategy |

```bash
# small-scale run (single dataset, N samples), as used by the refactor smoke gate
bash scripts/refactor_baseline.sh both

# full dataset suite (mmlu_pro / mt_bench / humaneval)
python scripts/run_eval_workload_tpot_suite.py --suite-config k12_transfer_step
```

The per-request TPOT harness itself lives in `benchmarks/eval_tpot/`; micro-benchmarks and profile analyzers live in `benchmarks/micro/`.

## Repository Layout

```
nanovllm/     runtime package (engine, scheduler, speculative, expert offload, layers)
benchmarks/   eval_tpot TPOT harness + micro/ benchmarks
scripts/      suite drivers, offline profiling, cost-model fit/validate/analyze chain
tests/        pytest suite
docs/         engineering docs, decision records (see docs/README.md)
artifacts/    tracked artifacts consumed by benchmark defaults (slot profiles, predictor runs)
archive/      frozen experiment scaffolding (pre-exps, one-off debug scripts, dated reports)
patches/      KTransformers patches used by CPU backends
```

`archive/` is kept for reproducibility of past experiments and is not part of any runtime or benchmark path.

## Relationship to upstream

Upstream nano-vllm remains the dense serving baseline (`inference_mode=standard`, `bench.py`). This fork tracks it loosely; the MoE offload and speculative subsystems are fork-specific.
