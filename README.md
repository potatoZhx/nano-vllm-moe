# nano-vllm-moe

A research inference engine for **MoE expert offloading + self-speculative decoding**, forked from [nano-vllm](https://github.com/GeeeekExplorer/nano-vllm). Primary targets are Qwen3-30B-A3B and DeepSeek-V2-Lite on a single consumer GPU with CPU expert execution (KTransformers CPUInfer direct binding).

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

`inference_mode` selects the execution path: `standard` (dense GPU), `heter` (offloaded MoE), `spec` (offloaded MoE + self-speculative decoding; the benchmarked mainline). DeepSeek-V2-Lite support includes MLA/YaRN attention, its dense first layer, routed and shared experts, static expert profiles and rerouting, eager and CUDA-graph execution, KT CPU offload, predictive expert prefetch, fixed draft lengths, and greedy or standard-sampling acceptance. Predictor-driven dynamic draft length is intentionally excluded until a DeepSeek-specific acceptance predictor is trained and validated.

The complete DeepSeek-V2-Lite implementation record, code walkthrough, troubleshooting notes, feature matrix, single-GPU acceptance evidence, and beginner guide are in [`docs/deepseek_v2_lite_adaptation.md`](docs/deepseek_v2_lite_adaptation.md).

## TPOT Benchmarks

Three reference configurations drive evaluation (`scripts/run_eval_workload_tpot_suite.py`):

| Path | Preset | Meaning |
|---|---|---|
| `k6_vpb4` | `k6_decode` | fixed K=6 draft, no stop policy — baseline |
| `k12_transfer_step` | `k12_transfer_step` | K=12 + transfer-aware dynamic stop + v3 verify cost model + acceptance predictor — target strategy |
| `deepseek_v2_lite_fixed_k4` | `deepseek_v2_lite_fixed_k4` | DeepSeek-V2-Lite, fixed K=4, 42/64 GPU expert slots, predictive prefetch enabled |

```bash
# small-scale run (single dataset, N samples), as used by the refactor smoke gate
bash scripts/refactor_baseline.sh both

# full dataset suite (mmlu_pro / mt_bench / humaneval)
python scripts/run_eval_workload_tpot_suite.py --suite-config k12_transfer_step

# DeepSeek-V2-Lite single-GPU fixed-draft acceptance suite
CUDA_VISIBLE_DEVICES=0 python scripts/run_eval_workload_tpot_suite.py \
  --suite-config deepseek_v2_lite_fixed_k4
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
