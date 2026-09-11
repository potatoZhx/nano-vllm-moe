# nano-vllm-moe

`nano-vllm-moe` is a research inference engine for running large sparse
mixture-of-experts models on one consumer GPU by combining a GPU expert cache,
CPU expert execution, self-speculative decoding, and predictive expert
prefetch. It is derived from
[nano-vllm](https://github.com/GeeeekExplorer/nano-vllm) and preserves its
continuous batching, paged KV cache, prefix caching, tensor parallelism, and
CUDA graph foundations.

The validated unified mainline targets:

- Qwen3-30B-A3B (`qwen3_moe`); and
- DeepSeek-V2-Lite (`deepseek_v2`), including MLA/YaRN, its dense first layer,
  routed and shared experts, and model-specific tokenizer/BOS semantics.

The unified branch described here is `integration/unified-mainline`. Its full
18-item integration plan and chronological implementation record are in
[`docs/unified_mainline_plan.md`](docs/unified_mainline_plan.md) and
[`docs/unified_mainline_execution_log.md`](docs/unified_mainline_execution_log.md).

## What is implemented

| Capability | Qwen3-30B-A3B | DeepSeek-V2-Lite |
|---|---|---|
| Native model and weight loading | Yes | Yes |
| Standard, heterogeneous, and speculative execution | Yes | Yes |
| GPU expert slots with CPU miss execution | Yes | Yes |
| `kt_direct` AVX2 BF16 CPUInfer backend | Yes | Yes |
| Eager, draft, decode, and verify CUDA graphs | Yes | Yes |
| Predictive expert prefetch | Yes | Yes |
| Fixed draft length | Explicit reproduction profiles | Explicit reproduction profiles |
| Training-free dynamic draft length | Default continuous K=1..9 online + logits + dual accuracy-gated route MPC | Default continuous K=1..9 with the same algorithm |
| Trained predictor/verify-cost dynamic length | Available as a retained explicit alternative | Rejected; the Qwen artifact is model-specific |
| Profile-weighted expert placement | Default | Infrastructure available; default is uniform |
| Explicit per-layer slot counts | Opt-in | Opt-in |
| Dynanmick profiling toolchain | Engine-wide; Qwen-specific layer probes where noted | Engine-wide without Qwen-only probes |
| Complete CACHED E1--E7 experiment semantics | Yes | No; generic collection/plotting components only |

The main execution path keeps all expert weights in CPU memory, caches the hot
subset of each MoE layer on GPU, executes cache misses through KTransformers
CPUInfer, and deterministically combines CPU and GPU contributions. In
speculative mode the target model drafts with substituted cached experts and
then verifies with the full routed expert set. Runtime route metadata drives
bounded expert transfers ahead of draft and verify segment boundaries.

See [`docs/architecture.md`](docs/architecture.md) for the call flow and
[`docs/README.md`](docs/README.md) for the complete documentation index.

## Validated automatic defaults

`LLM(model, config="auto")` selects a model profile only when the Hugging Face
`model_type` and visible hardware match. The current profiles require one
RTX 4090 with at least 23 GiB. A hardware mismatch fails explicitly; select
`generic` and provide overrides rather than silently using a machine-specific
profile.

| Model | Selected `auto` path | Default-ratio joint-safe validation | Gate |
|---|---|---:|---:|
| Qwen3-30B-A3B | training-free continuous K=1..9, paired-safe online/logits/route acceptance and joint route/reroute verify cost | 27.700802 vs fixed-K4 27.009273 ms/token (`+2.560%`), ratio 0.3125, 8×128 | <= 5% versus matching fixed control |
| DeepSeek-V2-Lite | the same algorithm and K=1..9 action space | 23.538785 vs fixed-K2 23.479238 ms/token (`+0.254%`), ratio 0.65625, 16×64 | <= 5% versus matching fixed control |

These are forward-only results on clean, noninterfering RTX 4090 resources,
not general hardware claims. Qwen used physical GPU 2 and logical CPUs 64--96;
DeepSeek used physical GPU 0 and CPUInfer's unrestricted 16-thread NUMA
binding. The selected joint-safe algorithm passed all eight disjoint-request
capacity cells, including both production maxima, with a 1.414% equal-cell
geometric fallback and 4.372% worst cell. Fixed K=6/K=4 and the predecessor
route-work profiles remain available for historical reproduction but are no
longer selected by `auto`.

The complete matrices, commands, semantic checks, compact reroute-artifact
provenance, and raw-result paths are in
[`docs/features/model_default_selection.md`](docs/features/model_default_selection.md).
Profiling and CACHED experiment switches remain disabled in production
profiles and did not participate in default selection.

The selected `model_free_joint` controller combines per-depth
online/logit/route acceptance experts with per-bucket route/reroute verify-cost
experts. Both chains now use paired one-standard-error fallback: the
acceptance path starts from online-only and admits logits/route only after
aligned prequential Brier evidence. At the default maximum ratios, disjoint
Qwen/DeepSeek multi-request runs were 2.56%/0.25% behind the best same-run
fixed controls; DeepSeek's historical 1x64 workload was also 6.13% faster than
same-run fixed K3. A short pilot can generate model/cache-specific prior
parameters without training a predictor:

```bash
python scripts/calibrate_model_free_dynamic_k.py results/pilot/model_free_joint \
  --model-family qwen --output results/pilot/controller.json \
  --output-toml results/pilot/controller.toml
```

The implementation, accuracy metrics, commands, and result paths are recorded
in [`docs/optimize_ops/model_free_dynamic_k_joint_route_controller_20260910.md`](docs/optimize_ops/model_free_dynamic_k_joint_route_controller_20260910.md)
and [`docs/optimize_ops/model_free_dynamic_k_acceptance_safe_fallback_20260910.md`](docs/optimize_ops/model_free_dynamic_k_acceptance_safe_fallback_20260910.md).
The production promotion and exact automatically calibrated default parameters
are recorded in
[`docs/optimize_ops/model_free_dynamic_k_joint_default_promotion_20260910.md`](docs/optimize_ops/model_free_dynamic_k_joint_default_promotion_20260910.md).

The Qwen RTX 4090 profile uses `kt_graph_output_copy="mapped"` to read small
CPU expert results through GPU kernels during verify, avoiding the queue of
expert-weight H2D copies. Set it to `"dma"` to restore the original transfer
path. Unsupported buffers automatically use DMA. See
[`docs/optimize_ops/mapped_cpu_output.md`](docs/optimize_ops/mapped_cpu_output.md)
for the ordering constraints and validation.

Qwen also defaults to pinned small-result readback (`cuda_readback_mode="pinned"`).
Replaying the original dynamic-K evaluation protocol gives 24.99 ms/token for
mapped output with pageable readback and 24.26 ms/token with pinned readback
(two independent 8×128 runs per mode, cache ratio 0.3125). The optional
`qwen_prefetch_pipeline` profile makes verify history available earlier;
its additional TPOT benefit has not been established. See
[`docs/optimize_ops/qwen_pinned_readback.md`](docs/optimize_ops/qwen_pinned_readback.md)
for the corrected baseline protocol, configuration and validation limits.

## Requirements and installation

Runtime requirements declared by the package are:

- Linux and Python 3.10--3.12;
- a CUDA-capable NVIDIA GPU with a compatible PyTorch installation;
- PyTorch >= 2.4, Triton >= 3.0, Transformers >= 4.51, FlashAttention, and
  xxHash; and
- KTransformers `kt-kernel`/`kt_kernel_ext` for the selected `kt_direct`
  production profiles.

Install the engine in editable mode:

```bash
python -m pip install -e .
```

Install analysis and plotting dependencies when running the CACHED toolchain:

```bash
python -m pip install -e '.[experiments]'
```

The selected production profiles use `kt_kernel_ext` with
`kt_direct_backend="avx2_bf16"`. Legacy llamafile backends instead use
`cpuinfer_ext` and accept its built extension through
`--kt-llamafile-extension-path`; their optional single-weight mode requires
applying
[`patches/ktransformers-single-weight.patch`](patches/ktransformers-single-weight.patch)
to the matching KTransformers source tree and rebuilding that extension.

Models and evaluation datasets are not distributed with this repository. The
recorded local paths under `/data1/` are reproducibility examples and can be
overridden.

## Configuration

All user-facing engine options are defined once in
[`configs/options.toml`](configs/options.toml). Machine-validated model profiles
live in [`configs/models/`](configs/models/), while opt-in experiment profiles
live in [`configs/experiments/`](configs/experiments/).

Configuration resolution order is:

```text
CLI flags / Python kwargs
  > explicitly selected profile
  > automatically selected model profile
  > schema base defaults
```

Accepted selectors are `auto`, `generic`, a profile name such as `cached` or
`dynanmick`, and a TOML path. The compatibility spelling `--optimized-config`
is accepted by the generic configuration CLI but conflicts with `--config` if
both are supplied.

After installation, inspect the complete typed schema and resolve an effective
configuration without loading model weights:

```bash
nanovllm-config --print-config-options

nanovllm-config \
  --model /data1/models/Qwen3-30B-A3B \
  --config auto \
  --dump-effective-config

nanovllm-config \
  --model /data1/models/DeepSeek-V2-Lite \
  --config auto \
  --max-model-len 4096 \
  --dump-effective-config results/effective-deepseek.toml
```

The same entry point is available as `python -m nanovllm.config`. Derived
values such as the loaded HF config, EOS ID, mode flags, and KV block count are
reported where relevant but are not independent user options.

### Python API

The offline API follows nano-vllm's `LLM`/`SamplingParams` interface:

```python
from nanovllm import LLM, SamplingParams

model = "/data1/models/Qwen3-30B-A3B"
llm = LLM(model, config="auto")
params = SamplingParams(temperature=0.6, max_tokens=256)
outputs = llm.generate(["Explain expert offloading in one paragraph."], params)
print(outputs[0]["text"])
```

Keyword arguments override profile values:

```python
llm = LLM(
    "/data1/models/DeepSeek-V2-Lite",
    config="auto",
    max_model_len=4096,
    engine_profile=False,
)
```

On hardware outside the validated automatic-profile contract, start from
`config="generic"` and explicitly choose the execution, cache, and CPU backend
settings appropriate for that machine.

### Execution modes

- `standard`: the upstream-style full model path;
- `heter`: heterogeneous GPU-cache/CPU-expert execution without speculation;
- `spec`: heterogeneous self-speculative decoding, selected by both validated
  model profiles.

## Correctness and performance reproduction

Run a fast configuration and workload-interface regression with:

```bash
python -m pytest -q \
  tests/test_file_config.py \
  tests/test_eval_tpot_config.py \
  tests/test_bench_eval_workload_tpot.py \
  tests/test_run_eval_workload_tpot_suite.py
```

The final maintained-suite selection passed with 648 tests, 7 skips, 8
explicitly deselected historical nodes, 3 passing subtests, and no failures or
errors. A raw collection of every file under `tests/` still reaches historical
nodes that refer to archived scripts, obsolete constructor signatures, or old
CUDA mocks. Their unchanged baseline fingerprint and the exact maintained
selection are recorded in
[`docs/unified_mainline_execution_log.md`](docs/unified_mainline_execution_log.md);
they are not presented as clean acceptance results.

For the validated 24-request Qwen gate, provide the MMLU-Pro validation JSONL
and choose any clean GPU/CPU allocation equivalent to the recorded resources:

```bash
REFACTOR_GPU=2 \
REFACTOR_CPU_LIST=64-96 \
REFACTOR_MMLU_JSONL=/path/to/mmlu_pro_validation.jsonl \
REFACTOR_BASELINE_OUT_ROOT=results/qwen_default_recheck \
bash scripts/refactor_baseline.sh k6
```

The direct DeepSeek fixed-K=4 acceptance entry is:

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/bench_eval_workload_tpot.py \
  --model-path /data1/models/DeepSeek-V2-Lite \
  --engine-config auto \
  --optimized-config deepseek_v2_lite_fixed_k4 \
  --request-mode per_layer_slots --num-samples 1 \
  --output-lens 64 --max-num-batched-tokens 512 --max-model-len 512 \
  --collect-profile true --save-profile-json true \
  --save-token-ids true --save-text true \
  --fail-fast true --fail-on-output-validation-error true \
  --output-dir results/deepseek_default_recheck
```

The failure-isolated workload suite retains the historical Qwen and DeepSeek
fixed/dynamic presets for explicit reproduction:

```bash
python scripts/run_eval_workload_tpot_suite.py --suite-config k6_vpb4
python scripts/run_eval_workload_tpot_suite.py --suite-config k12_transfer_step
python scripts/run_eval_workload_tpot_suite.py \
  --suite-config deepseek_v2_lite_fixed_k4 \
  --cuda-visible-devices 0
```

The local `k6_vpb4` suite intentionally fixes GPU 2 and CPUs 64--96 to preserve
its historical comparison contract. Use the direct benchmark for a different
clean resource allocation. DeepSeek rejects a multi-GPU visible-device list
for its single-GPU acceptance suite.

Training-free dynamic K is available for both maintained models without an
acceptance or verify-cost checkpoint. Both presets use the same
`online_guarded` controller: a request-local acceptance posterior multiplied by
relative sampler-entropy, then compared with a second asynchronous route-cache
acceptance expert. Strictly prequential request-local Brier loss selects between
online and logits; causal MAE then gates route acceptance before a global
verify-graph-bucket MPC evaluates online
draft/verify costs. A separate request-local route-conditioned residual model
adjusts verify cost only while its causal prequential MAE is no worse than the
base history model. Signals are sampled at every fourth decision boundary;
both Qwen and DeepSeek can choose every K=1..9. Positive observed acceptance
optimism and persistent
cost underestimation are corrected causally; there are no model-, GPU-, or
cache-ratio-specific millisecond hysteresis constants:

```bash
python scripts/run_model_free_dynamic_k_optimization.py \
  --model-family qwen --phase gate \
  --output-root results/model_free_qwen_gate

python scripts/run_model_free_dynamic_k_optimization.py \
  --model-family deepseek --phase gate \
  --output-root results/model_free_deepseek_gate

# Lower-variance DeepSeek paired gate using real dataset requests.
python scripts/run_model_free_dynamic_k_optimization.py \
  --model-family deepseek --phase gate --cases fixed_k4,model_free \
  --deepseek-workload mmlu_pro --deepseek-dataset-samples 16 \
  --deepseek-dataset-offset 0 --cache-ratio 0 \
  --warmup-verify-buckets \
  --output-root results/model_free_deepseek_mmlu16_gate

# Complete integer fixed-K oracle sweep across both models and capacities.
python scripts/run_model_free_dynamic_k_capacity_matrix.py \
  --model-families qwen,deepseek --cache-ratios 0.10,0.20,0.30 \
  --paired-repeats 1 --warmup-verify-buckets \
  --output-root results/model_free_dynamic_k_capacity_matrix

# Reproduce the historical DeepSeek one-request, approximately 20 ms workload.
python scripts/run_model_free_dynamic_k_capacity_matrix.py \
  --model-families deepseek --cache-ratios 0.65625 \
  --deepseek-workload per_layer_slots --paired-repeats 1 \
  --warmup-verify-buckets \
  --output-root results/model_free_deepseek_per_layer_matrix

# The same complete oracle matrix with a new output-length workload axis.
python scripts/run_model_free_dynamic_k_capacity_matrix.py \
  --model-families qwen,deepseek --cache-ratios 0.20 \
  --qwen-output-tokens 64 --deepseek-output-tokens 128 \
  --paired-repeats 1 --warmup-verify-buckets \
  --output-root results/model_free_dynamic_k_output_matrix

# Build auditable per-model/per-capacity priors from observable-prefix pilots.
python scripts/calibrate_model_free_dynamic_k_matrix.py \
  --model-family qwen \
  --output-root results/model_free_dynamic_k_calibrations \
  results/qwen_capacity_pilot_1 results/qwen_capacity_pilot_2

# Apply the matching rounded-slot artifact to every dynamic matrix cell.
python scripts/run_model_free_dynamic_k_capacity_matrix.py \
  --model-families qwen,deepseek --cache-ratios 0.10,0.20,0.30 \
  --controller-calibration-root results/model_free_dynamic_k_calibrations \
  --paired-repeats 1 --warmup-verify-buckets \
  --output-root results/model_free_dynamic_k_calibrated_matrix
```

This matrix now defaults to `model_free_joint` and automatically appends each
model's production maximum cache ratio: Qwen 0.3125 and DeepSeek 0.65625. Use
`--no-include-model-default-max-ratio` only for an explicitly narrower run.

The matrix command changes only the workload/cache capacity and defaults to
the shared `model_free_joint` case. It never tunes against the measured test
requests. Explicit `--controller-calibration-root` artifacts can supply
auditable model/cache-specific priors produced beforehand by the training-free
matrix calibrator. Artifacts are keyed by model family plus actual rounded
expert slots and identity-validated by the child runner before use. DeepSeek's
context and batched-token budgets expand
automatically for a longer output, and the full deterministic port range is
validated before any cell launches. A repeat count of one is a forward-only
sweep; larger counts retain alternating-order support for explicit variance
audits.

The paired-safe joint controller plus automatically calibrated observable-prefix
priors passed forward-only disjoint-request checks at all maintained capacity
points, including the two production maxima. Qwen at actual cache ratios
0.1015625/0.203125/0.296875/0.3125 measured
`+3.153%/-0.068%/-4.177%/+2.560%`; DeepSeek at
0.09375/0.203125/0.296875/0.65625 measured
`+2.107%/+3.371%/+4.372%/+0.254%` against the best current fixed controls.
All eight cells pass the 5% contract; the equal-cell geometric fallback is
1.414%. Both acceptance and verify-cost decisions retain causal draft
route/reroute signals, while their paired accuracy gates fall back to safer
online/history predictions when those signals have not earned admission.

With DeepSeek's candidate space expanded to K1..9, forward-only 16-request
MMLU-Pro sweeps at 6/64, 13/64, and 19/64 expert-cache slots measured dynamic
deltas of `+1.724%/+3.891%/-0.616%` against the full fixed oracle. The oracle
changed from K1 at the first two capacities to K2 at 19/64, while the shared
dynamic policy required no ratio-specific configuration. The historical
one-request workload is also exposed by the matrix runner; its high-variance
K8 result is retained as a negative diagnostic rather than a tuning target.

The latest controller separates the online posterior and logits/entropy guard
into two request-local experts, then applies the existing route expert to the
selected base. The logits gate uses causal cumulative Brier loss, a proper
score for the acceptance probabilities consumed by expected TPOT; the route
gate keeps causal MAE. A forward-only 10%/20%/30% sweep passed the 5%
fixed-oracle fallback in all six cells: Qwen measured
`-0.695%/-5.611%/+2.489%`, and DeepSeek measured
`+1.730%/-1.611%/+1.869%`. Five cells improved over the prior MAE logits gate,
and the equal-cell geometric delta was `-0.344%`. No model-, ratio-, workload-,
or GPU-specific threshold was added, and the route signal remains active in
both acceptance and verify-cost modeling.

With that policy frozen, disjoint MMLU-Pro slices at approximately 20% cache
measured Qwen at `+1.727%` versus its complete K1..9 oracle K3 and DeepSeek at
`-0.793%` versus its complete K1..9 oracle K1. Only DeepSeek's previously
missing K7--K9 points were added; no existing fixed point was rerun and no
reverse sweep was used. The two-cell geometric fallback was `+0.459%`, while
route-conditioned verify cost reduced MAE by 14.80%/9.58%.

When CPU expert execution is enabled, the engine derives a reusable one-expert
GPU staging pair from the largest loaded gate/up/down tensor shapes. Large
prefills rejected by the CPU backend reuse those stable buffers instead of
allocating weights on every layer/request. The staging guard and post-sizing
runtime reserve are rounded to separate whole KV blocks. Both ordinary CPU
tensors and CPUInfer NUMA-sharded weights participate in sizing and staging, so
integer division cannot hide one budget inside the other's remainder. This is
automatic across model shape, dtype, GPU capacity, cache ratio, and output
length; no per-model memory constant is exposed.

The final forward-only long-output check used current-code fixed controls. Qwen
8×64 dynamic was `37.016611 ms/token`, 4.075% faster than fixed K3; DeepSeek
16×128 dynamic was `42.278477 ms/token`, 4.603% slower than fixed K1 and still
inside the 5% contract. Both completed all requests with continuous K1..9 and
real bucket warmup; the equal-cell geometric delta was `+0.170%`.

On the recorded RTX 4090 server, the clean post-reserve output-length matrices
passed all four per-repeat oracle gates: DeepSeek 16-request × 128-token output
was 0.855% faster than its paired fixed oracle, while Qwen 8-request × 64-token
output was within 1.359%; the equal-cell geometric fallback was 0.246%. Both
models used the same policy without per-cell tuning, and route-conditioned
verify-cost MAE improved by 16.87% and 10.70%, respectively.

Semantic and ordinary online-cost state is request-scoped: acceptance
posterior, relative entropy/route references, and request draft/verify
cost/error EMAs reset when the sequence identity changes. Profile reset only
clears telemetry. The explicit untimed verify-bucket warmup table is a separate
system-local prior and deliberately persists across requests.

The adaptive-risk Qwen 24-request gate measured 25.928680 ms/token, 0.621%
faster than the same-workload fixed K6 result and below the historical 2% hard
gate. A repeat on physical GPU 3 measured 25.704401 ms/token with 24/24 valid
requests, also passing the hard gate. The first DeepSeek 8-request paired gate
measured 22.942187 versus 23.777099 ms/token (`-3.511%`). Across three
order/prompt-range runs (24 paired measurements), DeepSeek measured 23.464417
versus 23.408342 ms/token (`+0.240%`, statistical parity); 13/24 requests were
faster. On physical GPU 1, two
order-balanced DeepSeek runs measured 22.272302 versus 23.232423 ms/token
(`-4.133%`). At that checkpoint these were two physical cards per model but
still one server and one GPU class, so the profiles remained opt-in and
production `auto` remained fixed K6/K4. The later promotion decision is
summarized above.

After making controller state request-scoped, the Qwen 24×512 gate measured
25.560834 ms/token (`-2.031%` versus fixed K6). Two order-balanced DeepSeek
16-request runs measured 23.204352 versus 23.676701 ms/token in aggregate
(`-1.995%`), with 64/64 outputs valid. A round-residual verify-cost candidate
was rejected because its two-GPU Qwen formal mean regressed by 0.366%; both the
negative candidate and the accepted lifecycle experiment remain documented.

For capacity sensitivity, pass the same nonzero `--cache-ratio` override to
both paired cases. At DeepSeek ratio 0.50, two execution-order runs (16 request
measurements) produced 27.654648 ms/token for dynamic K versus 28.673747 for
fixed K4 (`-3.554%`). The driver includes cache ratio in comparison
compatibility, so this result is not compared with the default-capacity
historical absolute gate.

The continuous-controller node removes the coarse K endpoints. On matched 8×128 Qwen
ratio-0.30 measurements it selected K throughout 1..8 and measured 28.691899
ms/token versus fixed K6 at 28.289825 (`+1.421%`); at ratio 0.10 it measured
46.373468 versus fixed K1 at 45.812117 (`+1.225%`). On 16×64 DeepSeek it measured
22.474185 versus fixed K4 at 21.683014 (`+3.649%`) with 42/64 cache slots, and
49.700473 versus fixed K1 at 49.092269 (`+1.239%`) with 6/64 slots. All pass the
configured 5% fallback contract. A prefill warmup alone cannot execute verify;
`--warmup-verify-buckets` performs untimed real speculative calls for every
configured bucket and supplies a system-local cost prior.

The analyzer now reports observable acceptance bias/MAE/Brier/ECE, draft and
verify cost accuracy by bucket, step-aligned route-predicted versus actual CPU
execution, route-conditioned prequential cost shadow accuracy, and MPC
target/chosen-K histograms. Explicit temporal alignment raises the route-count
proxy's bucket-centered correlation with verify cost to 0.76 on Qwen and 0.61
on DeepSeek; the request-local shadow reduces verify-cost MAE by 12.5% and
13.5% respectively. The active accuracy-gated follow-up passed both paired
model gates: Qwen improved 2.291% versus fixed K6 and DeepSeek improved 3.588%
versus fixed K4. Its fresh component screens reduced verify-cost MAE by
10.58% on Qwen and 9.49%/11.03% across two DeepSeek repeats.

The shared K1..9 profiles now condition that online route-cost
expert on `CPU route ratio * verify token count`, so each MPC candidate gets a
shape-aware correction without offline coefficients. Strict request-local
replay improves active cost MAE by 3.75% on Qwen and 1.10% on DeepSeek. In the
latest forward-only same-code checks, Qwen measured 36.375 ms versus fixed K3
at 37.599 ms (-3.254%), while DeepSeek measured 42.813 ms versus fixed K1 at
40.796 ms (+4.943%); both satisfy the 5% contract. This predecessor policy is
retained as the explicit `model_free_dynamic_k` experiment alias; `auto` now
selects its paired-safe joint route/reroute successor.

The current accuracy-gated acceptance/cost policy has now passed all six
Qwen/DeepSeek cells at approximately 10%, 20%, and 30% cache without per-cell
controller tuning. Its paired geometric deltas against each repeat's complete
or previously established integer fixed-K oracle are Qwen
`-1.082%/-0.083%/+2.776%` and DeepSeek
`+4.943%/+0.955%/+4.612%`; the equal-weight six-cell delta is `+1.995%`.
Nine of twelve individual pairs pass 5%, so this is an aggregate result rather
than a claim that every noisy repeat passes.

With that policy frozen, a disjoint-request validation changed Qwen to
MMLU-Pro offset 16--23 and DeepSeek to offset 32--47, then repeated each
model's complete integer fixed-K sweep at approximately 20% cache. Qwen's two
paired deltas were `+4.034%/+3.552%` (geomean `+3.793%`); DeepSeek's were
`+1.634%/-1.102%` (geomean `+0.256%`). All four individual pairs passed 5%,
and the dynamic actions covered every integer K=1..9 on Qwen and K=1..6 on
DeepSeek without workload-specific tuning.

The experiment runner can now execute order-balanced paired repeats. It first
computes each dynamic/fixed ratio within a repeat, then gates their geometric
mean, so absolute server drift is not mistaken for an algorithm change. A
shared small-sample confidence shrink prevents one noisy verify-bucket warmup
residual from collapsing a request to K=1. In two interleaved repeats, Qwen at
cache ratio 0.30 measured -3.004% versus fixed K6 and DeepSeek at 0.65625
measured -0.994% versus fixed K4; all four individual pairs stayed within the
5% fallback contract. Both models still use the same controller and every
integer K in their graph-supported range.

Every new runner invocation writes an `environment.json` provenance manifest
with the selected GPU UUID/model/PCI bus/memory/driver, host CPU/NUMA contract,
and Git revision. `comparison.json` and `runner.status.json` link that manifest,
so results copied between servers retain their hardware identity; unavailable
GPU discovery is recorded without aborting the benchmark.

See
[`docs/features/model_free_dynamic_k.md`](docs/features/model_free_dynamic_k.md)
for the mechanism and
[`docs/optimize_ops/model_free_dynamic_k_optimization_20260906.md`](docs/optimize_ops/model_free_dynamic_k_optimization_20260906.md)
for the live progress ledger; the Qwen and DeepSeek commit-local records are
[`docs/optimize_ops/model_free_dynamic_k_qwen_20260906.md`](docs/optimize_ops/model_free_dynamic_k_qwen_20260906.md)
and
[`docs/optimize_ops/model_free_dynamic_k_deepseek_20260906.md`](docs/optimize_ops/model_free_dynamic_k_deepseek_20260906.md).
The adaptive cost/risk controller node is documented separately in
[`docs/optimize_ops/model_free_dynamic_k_adaptive_risk_20260907.md`](docs/optimize_ops/model_free_dynamic_k_adaptive_risk_20260907.md).
The cache-capacity gate and negative route/entropy experiments are recorded in
[`docs/optimize_ops/model_free_dynamic_k_capacity_generalization_20260907.md`](docs/optimize_ops/model_free_dynamic_k_capacity_generalization_20260907.md).
The second-device gates, short-workload negative sample, and environment
manifest are recorded in
[`docs/optimize_ops/model_free_dynamic_k_device_generalization_20260907.md`](docs/optimize_ops/model_free_dynamic_k_device_generalization_20260907.md).
The request-state lifecycle, rejected round-residual cost candidate, enlarged
DeepSeek dataset gate, and latest Qwen formal gate are recorded in
[`docs/optimize_ops/model_free_dynamic_k_request_isolation_20260907.md`](docs/optimize_ops/model_free_dynamic_k_request_isolation_20260907.md).
The continuous graph MPC, real verify warmup, 5% matched-fixed/optional-oracle gate, component
accuracy metrics, and accepted/negative experiments are recorded in
[`docs/optimize_ops/model_free_dynamic_k_continuous_mpc_20260907.md`](docs/optimize_ops/model_free_dynamic_k_continuous_mpc_20260907.md).
The step-aligned route-count proxy, rejected every-step collection, online
route-conditioned verify-cost shadow, and server-drift audit are recorded in
[`docs/optimize_ops/model_free_dynamic_k_route_cost_shadow_20260907.md`](docs/optimize_ops/model_free_dynamic_k_route_cost_shadow_20260907.md).
The interleaved paired-repeat runner, rejected unshrunk result, shared
small-sample cost-risk confidence, and accepted two-model measurements are in
[`docs/optimize_ops/model_free_dynamic_k_paired_cost_risk_20260907.md`](docs/optimize_ops/model_free_dynamic_k_paired_cost_risk_20260907.md).
The accuracy-gated active route-cost model, E117/E118 paired measurements, E119
component profile, and promotion into both model-free profiles are in
[`docs/optimize_ops/model_free_dynamic_k_route_cost_active_20260907.md`](docs/optimize_ops/model_free_dynamic_k_route_cost_active_20260907.md).
The unchanged shared profile's approximately 10% cache-capacity paired oracle
check, continuous-K action distributions, component accuracy, and route-cost
fallback rates are in
[`docs/optimize_ops/model_free_dynamic_k_low_capacity_active_20260907.md`](docs/optimize_ops/model_free_dynamic_k_low_capacity_active_20260907.md).
The acceptance route-expert accuracy gate, complete continuous fixed-oracle
matrix driver, medium/low-capacity paired results, and expert-level calibration
are in
[`docs/optimize_ops/model_free_dynamic_k_acceptance_route_gate_20260907.md`](docs/optimize_ops/model_free_dynamic_k_acceptance_route_gate_20260907.md).
The completed 10%--30% six-cell capacity result, full 30% fixed curves,
continuous action histograms, and component accuracy are in
[`docs/optimize_ops/model_free_dynamic_k_capacity_matrix_20260907.md`](docs/optimize_ops/model_free_dynamic_k_capacity_matrix_20260907.md).
The frozen-policy disjoint-request validation, complete fixed curves, continuous
K coverage, component accuracy, and invalid-port startup audit are in
[`docs/optimize_ops/model_free_dynamic_k_workload_generalization_20260907.md`](docs/optimize_ops/model_free_dynamic_k_workload_generalization_20260907.md).
The automatic output-length axis, DeepSeek token-budget derivation, port-range
fail-fast, and dry-run verification are in
[`docs/optimize_ops/model_free_dynamic_k_workload_axis_runner_20260907.md`](docs/optimize_ops/model_free_dynamic_k_workload_axis_runner_20260907.md).
The shared DeepSeek K1..9 action space, forward-only 10%--30% fixed curves,
workload selector, component accuracy, and historical approximately 20 ms
diagnostic are in
[`docs/optimize_ops/model_free_dynamic_k_deepseek_k9_matrix_20260908.md`](docs/optimize_ops/model_free_dynamic_k_deepseek_k9_matrix_20260908.md).
The request-local online/logits accuracy gate, six-cell forward validation,
component calibration, retained route signals, and rejected cold-start
ablations are in
[`docs/optimize_ops/model_free_dynamic_k_logits_accuracy_gate_20260908.md`](docs/optimize_ops/model_free_dynamic_k_logits_accuracy_gate_20260908.md).
The proper-scoring Brier gate, improved six-cell results, probability-calibration
metrics, and historical approximately 20 ms diagnostic are in
[`docs/optimize_ops/model_free_dynamic_k_brier_gate_20260908.md`](docs/optimize_ops/model_free_dynamic_k_brier_gate_20260908.md).
The frozen-policy disjoint-request validation, completed DeepSeek K1..9 curve,
and component-accuracy results are in
[`docs/optimize_ops/model_free_dynamic_k_brier_disjoint_validation_20260908.md`](docs/optimize_ops/model_free_dynamic_k_brier_disjoint_validation_20260908.md).
The reusable GPU fallback staging buffers, independently rounded memory guard,
forward-only same-version controls, component accuracy, and invalid-run audit
are in
[`docs/optimize_ops/model_free_dynamic_k_fallback_staging_20260908.md`](docs/optimize_ops/model_free_dynamic_k_fallback_staging_20260908.md).
The shared route-ratio × verify-token cost feature, strict request-local replay,
forward-only Qwen/DeepSeek controls, and feature-level accuracy metrics are in
[`docs/optimize_ops/model_free_dynamic_k_route_work_cost_20260908.md`](docs/optimize_ops/model_free_dynamic_k_route_work_cost_20260908.md).
The automatic-default promotion, exact configuration, evidence boundary, and
config tests are in
[`docs/optimize_ops/model_free_dynamic_k_default_promotion_20260908.md`](docs/optimize_ops/model_free_dynamic_k_default_promotion_20260908.md).
The per-capacity training-free calibration pipeline, disjoint 10%--30% plus
default-maximum validation, component accuracy, and exact result paths are in
[`docs/optimize_ops/model_free_dynamic_k_auto_calibrated_capacity_20260910.md`](docs/optimize_ops/model_free_dynamic_k_auto_calibrated_capacity_20260910.md).
The subsequent `auto` promotion, model-specific default-capacity priors, legacy
opt-in preservation, and configuration equivalence checks are in
[`docs/optimize_ops/model_free_dynamic_k_joint_default_promotion_20260910.md`](docs/optimize_ops/model_free_dynamic_k_joint_default_promotion_20260910.md).

The commit-local record for the shared logits + route implementation is
[`docs/optimize_ops/model_free_dynamic_k_unified_guarded_20260907.md`](docs/optimize_ops/model_free_dynamic_k_unified_guarded_20260907.md).

## Profiling and CACHED experiments

The `dynanmick` and `cached` profiles are opt-in and default their instrumentation
switches to off. Enabling an experiment never changes automatic production
selection.

Dynanmick provides NVTX ranges, CUDA profiler ranges, separate torch/nsys
capture paths, verify-length buckets, and fine-grained publication/submission/
segment counters. Usage and real trace validation are documented in
[`docs/features/dynanmick_profiling.md`](docs/features/dynanmick_profiling.md).

CACHED provides the E1/E5 ablation workflow, E6 cache/K sensitivity, E2--E4
mechanism analysis, E7 overhead/boundary analysis, strict collectors, and local
PNG/PDF plotting. Full experimental semantics are promised only for Qwen.

Validate every generated CACHED command without claiming resources:

```bash
python scripts/run_cached_eval_driver.py \
  --dry-run --phases all \
  --output-root results/cached/driver_dry_run
```

Run a disconnect-safe small sample chain:

```bash
python scripts/run_cached_eval_driver.py \
  --smoke --detach --phases e1_e5,analyze,plot \
  --gpu auto --cpus 64-96 --analysis-cpus 0-31 \
  --output-root results/cached/driver_smoke
```

Full runs detach by default, guard the requested single GPU and CPU set before
each GPU phase, write atomic status/manifests, support `--resume`, and isolate
analysis CPUs. Independent experiments may run in parallel only when each has
a clean physical GPU, a sufficient disjoint CPU set, and no interference. See
[`docs/features/cached_driver_plotter.md`](docs/features/cached_driver_plotter.md)
for all phases, resume validation, result schemas, and plotting inputs.

## Results and artifact policy

Generated raw results, profiles, CSV files, logs, and PNG/PDF figures belong
under ignored `results/`; they are not committed. Feature documents record the
commands, locations, and verified headline values. Tracked runtime inputs live
under `artifacts/`.

After an experiment issue is corrected, erroneous, superseded, or otherwise
invalid raw source files are removed. The feature document and
[`docs/unified_mainline_execution_log.md`](docs/unified_mainline_execution_log.md)
retain the diagnosis and cleanup record.

## Repository layout

```text
nanovllm/      engine, scheduler, models, MoE layers, expert cache/prefetch
configs/       typed option schema plus model and experiment TOML profiles
benchmarks/    eval_tpot harness and focused microbenchmarks
scripts/       benchmark suites, profilers, CACHED drivers and analyzers
tests/         configuration, CPU, CUDA lifecycle, workflow, and regression tests
artifacts/     tracked slot, reroute, and predictor inputs
docs/          architecture, feature records, decisions, and process ledger
patches/       KTransformers extension patches required by selected CPU paths
archive/       frozen historical reports and obsolete experiment scaffolding
results/       ignored generated evidence and plots
```

`archive/` is retained for historical reproducibility and is not a runtime or
benchmark dependency.

## Known limits

- The automatic profiles are validated only for a single 24 GiB
  RTX 4090. Other hardware requires an explicit `generic` or custom profile.
- DeepSeek-V2-Lite and Qwen now default to the same training-free continuous
  K1..9 controller. A Qwen-trained acceptance predictor is never reused for
  DeepSeek's 26 MoE layers and different routing distribution.
- Complete CACHED experiment semantics are Qwen-only; DeepSeek can use only
  the explicitly model-agnostic collectors and plotting components.
- The production offload path requires a compatible KTransformers extension
  and substantial host memory for expert weights.
- Tensor-parallel infrastructure is inherited, but the performance gates and
  DeepSeek acceptance described here are single-GPU results.
- This repository is a research engine and does not provide the full serving,
  model, or hardware coverage of upstream vLLM.

## Relationship to upstream

Upstream nano-vllm remains the dense serving baseline. MoE expert offload,
self-speculation, predictive expert prefetch, model-aware profiles, dynanmick
instrumentation, and the CACHED workflows are fork-specific.
