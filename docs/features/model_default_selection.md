# Model default selection and dynamic-K promotion

Original fixed-default record: 2026-09-05
Superseding dynamic-K decision: 2026-09-08

## Current superseding `auto` decision

The 2026-09-05 fixed K=6/K=4 selection below remains the historical baseline.
On 2026-09-08 both RTX 4090 model profiles were promoted to the same
training-free continuous K1..9 controller: request-local online/logits/route
acceptance experts, a Brier-loss selector, global verify-bucket MPC, and an
accuracy-gated `CPU route ratio * verify token count` cost correction. No
acceptance or verify-cost checkpoint is loaded. Fixed K profiles remain
explicit benchmark reproduction paths.

The complete forward-only 10%/20%/30% predecessor-policy matrix was 6/6 inside
the 5% matching-fixed-oracle contract, with Qwen deltas
`-0.695%/-5.611%/+2.489%` and DeepSeek deltas
`+1.730%/-1.611%/+1.869%`. The final route-work feature was then validated on
the longer 20% workloads: Qwen `-3.254%` against K3 and DeepSeek `+4.943%`
against K1. Its strictly causal multi-capacity replay improved active verify
cost MAE by 3.75% and 1.10%, respectively. See
[`../optimize_ops/model_free_dynamic_k_default_promotion_20260908.md`](../optimize_ops/model_free_dynamic_k_default_promotion_20260908.md)
for the exact fields, paths, and evidence boundary.

On 2026-09-10, DeepSeek's `auto` model profile and maintained dynamic-K9
benchmark preset increased `kt_num_threads` from 16 to 32 after a same-affinity
ABBA comparison reduced mean TPOT by 7.11% at cache ratio 0.65625. This is a
CPU-resource update; the earlier capacity matrix below was not rerun. See
[the CPU thread tuning report](../optimize_ops/deepseek_cpu_threads_20260910.md)
for the hardware requirement, fixed-route equality checks and complete results.

## Historical fixed-default record

This record closed plan item 17. It promoted the fastest semantically valid
single-RTX-4090 production configuration measured for Qwen3-30B-A3B and
DeepSeek-V2-Lite. At that time both `LLM(model, config="auto")` model profiles
and the evaluation defaults described the selected fixed paths.

## Provenance and pre-implementation audit

The current mainline was audited before changing any runtime code. Every
eligible mechanism was already present, so this feature is a configuration and
evidence change only:

- B2 production-mode consumption-diagnostic gate: `single-weight@ac254df`;
- B4 fused cache-LUT publication: `single-weight@fc0c406`;
- B7/B7a recent-verify phase-1 selection and budget two:
  `single-weight@41008d4` and `single-weight@1602a85`;
- the single-weight storage path already retained at base `3979ea5`;
- complete DeepSeek support from `5b13ac3` and `d16cece`, integrated as
  `6fefd94`;
- predictive prefetch and verify graph-bucket completion already integrated in
  the preceding unified-mainline commits.

There was no missing runtime feature to reimplement. Explicit per-layer slots,
profiling, device-scalar publication, batched publication, compact/all-CPU
verify, segment overrides, post-replay submission, and the CACHED workflow are
opt-in experiment facilities and were excluded from production selection.

## Historical selected fixed defaults

### Qwen3-30B-A3B

The historical RTX 4090 automatic profile used speculative fixed K=6, 40 GPU experts per
layer allocated from the tracked slot profile, entropy/cache-biased rerouting,
predictive prefetch, B4 fused LUT publication, B7a recent-verify phase-1 with a
budget of two, complete verify buckets `[3, 5, 7, 10, 13]`, and the retained
16-thread AVX2 BF16 single-weight CPU backend. Dynamic acceptance prediction is
off.

The reroute policy needs only activation frequency for initial placement and
frequency seeding. The production profile therefore uses the compact tracked
artifact:

```text
artifacts/reroute/qwen3-30b-a3b-act-frequency.safetensors
shape: 48 x 128 act_freq
size: 24,944 bytes
sha256: 10d88d287d20de24eed495188336fb9e5e1ec2209809c95de097e2eb5f67d1ef
```

It was extracted without numeric change from the valid ignored source
`results/reroute_impl_20260531/offline_profile_20260531_203257.safetensors`
(source SHA256
`7affd4b6d6aa6ab122b9311fe17c42a7ea072db3812929dfbd0ecbdae193e72e`).
The loader test verifies the shape, source metadata, and absence of unused
conditional-similarity tensors.

### DeepSeek-V2-Lite

The historical RTX 4090 automatic profile used fixed K=4, 42/64 GPU experts per MoE
layer, round-robin draft substitution, predictive expert prefetch, B4 fused LUT
publication, verify bucket `[5]`, and the retained 16-thread AVX2 BF16
single-weight CPU backend. B7a recent-verify phase-1 is not selected for this
model. Dynamic draft-length prediction remains off because no DeepSeek
acceptance predictor is available.

### Default state and applicability

At this historical checkpoint the values above lived in
`configs/models/qwen3-30b-a3b.toml` and
`configs/models/deepseek-v2-lite.toml`; the fixed profiles now remain explicit
reproduction paths. Current `auto` applies only when it detects the
matching HF `model_type`, one RTX 4090, and at least 23 GiB of device memory.
Other hardware must use `generic` or an explicit profile. CLI flags and Python
keyword arguments still override the profile.

All experiment-only switches remain `false` in both effective configurations:

```text
engine_profile, spec_profile, profile_nvtx_ranges,
device_lut_scalar_copy, batch_deferred_publish,
verify_compact_gpu_routes, verify_all_cpu_experts,
dual_queue_verify_submit_after_replay, dual_queue_timing_block
```

The benchmark default and suite default are now `k6_decode`/`k6_vpb4`.
`k12_transfer_step` remains an explicit dynamic-K alternative, and
`deepseek_v2_lite_fixed_k4` remains the DeepSeek benchmark preset.

## Performance selection

Long runs used disconnect-safe transient services. Qwen used clean GPU 2 and
the required disjoint `taskset 64-96`; DeepSeek used clean GPU 0 and the full
host affinity because CPUInfer owns its 16-thread NUMA binding and warns that an
outer taskset makes this model 7--10 times slower. No two runs shared a GPU or
CPU allocation.

### Qwen first-stage comparison

All rows use MMLU-Pro validation samples 0--23, one request at a time, exactly
512 generated tokens, seed 20260719 plus the request index, GPU 2, and CPUs
64--96.

| Candidate | B4 | B7a | Mean TPOT (ms/token) | Valid |
|---|---:|---:|---:|---:|
| dynamic K<=12 | on | on | 27.235455 | 24/24 |
| dynamic K<=12 | off | on | 29.390572 | 24/24 |
| dynamic K<=12 | on | off | 27.561193 | 24/24 |
| fixed K=6 | on | on | **25.665730** | 24/24 |

Fixed K=6 was 5.76% faster than the otherwise retained dynamic-K combination,
so the final removal check was repeated on fixed K=6 with the compact tracked
artifact:

| Fixed-K=6 combination | Mean TPOT (ms/token) | Delta versus selected | Valid |
|---|---:|---:|---:|
| no B4 | 28.482340 | +10.49% | 24/24 |
| no B7a | 26.301480 | +3.07% | 24/24 |
| neither | 27.445056 | +7.11% | 24/24 |
| B4 + B7a | **25.494167** | selected | 24/24 |

The final automatic/default run used `--engine-config auto` and did not pass an
`--optimized-config` override. Its complete argv is stored in the summary:

```bash
taskset --cpu-list 64-96 env CUDA_VISIBLE_DEVICES=2 \
  /home/linke/miniconda3/envs/nano_moe_refactor/bin/python \
  scripts/bench_eval_workload_tpot.py \
  --model-path /data1/models/Qwen3-30B-A3B \
  --engine-config auto \
  --dataset mmlu_pro --request-mode dataset \
  --mmlu-pro-path results/cached/e1_e5_smoke_20260831/inputs/mmlu_pro_validation.jsonl \
  --num-samples 24 --output-lens 512 \
  --decode-driver generate --save-token-ids true --save-text true \
  --reset-seed-after-warmup true --fail-fast true \
  --fail-on-output-validation-error true --skip-existing false \
  --seed 20260719 --dist-port-base 41500 \
  --output-dir results/model_defaults_20260904/qwen_final_default
```

Result: 24/24 valid, fixed 512-token outputs, mean `26.602455`, p50
`26.416368`, p90 `28.975650`, and p99 `31.361735 ms/token`. This is 1.33%
faster than the documented `26.959701` reference and below its 2% gate of
`27.498895 ms/token`.

### DeepSeek comparison

All rows use one 64-token per-layer prompt, fixed K=4, standard sampling,
clean GPU 0, and CPUInfer's unrestricted 16-thread NUMA binding.

| Candidate | B4 | B7a | TPOT (ms/token) | Valid |
|---|---:|---:|---:|---:|
| control | off | off | 24.153517 | 1/1 |
| fused LUT | on | off | **21.409600** | 1/1 |
| recent phase-1 | off | on | 22.519889 | 1/1 |
| fused + recent | on | on | 23.512890 | 1/1 |

B4 alone is 11.36% faster than the control, 4.93% faster than B7a alone, and
8.95% faster than their combination. The final auto-profile run was:

```bash
env CUDA_VISIBLE_DEVICES=0 \
  /home/linke/miniconda3/envs/nano_moe_refactor/bin/python \
  scripts/bench_eval_workload_tpot.py \
  --model-path /data1/models/DeepSeek-V2-Lite \
  --engine-config auto --optimized-config deepseek_v2_lite_fixed_k4 \
  --request-mode per_layer_slots --num-samples 1 --output-lens 64 \
  --max-num-batched-tokens 512 --max-model-len 512 \
  --collect-profile true --engine-profile false \
  --save-profile-json true --save-token-ids true --save-text true \
  --reset-profile-before-request true --reset-seed-after-warmup true \
  --fail-fast true --fail-on-output-validation-error true \
  --skip-existing false --seed 20260719 --dist-port-base 41800 \
  --output-dir results/model_defaults_20260904/deepseek_final_default
```

Result: 1/1 valid, 64 tokens, `21.544278 ms/token`. This is 2.60% faster than
the documented `22.119` reference and below its 2% gate of
`22.561380 ms/token`.

## Semantic validation

Qwen candidate/default and the fixed-K=6 scalar/B7a-off control were run with
temperature zero, greedy acceptance, the same MMLU sample, and 64 output
tokens. Their token arrays are exactly equal, with digest
`aea59835e009ba50e88504699636ca6e53462af60bd0a31ac23a15a8f4c5e422`.

DeepSeek used the same 73-token prompt as the official HF reference in
`deepseek_v2_lite_adaptation.md`. Two independent default runs have identical
64-token arrays and digest
`9e888be6764afe0ead7d82a39e99ce78d1a3a38a9db116eaa40ba5ebed5ceca0`.
Both begin with the official 16-token greedy prefix:

```text
185, 1679, 207, 16, 13, 30153, 185, 185,
66159, 16490, 10161, 12, 994, 12, 20954, 1269
```

A scalar control initially reproduced that prefix but did not reproduce its
own 64-token output on a second process; the repeat diverged at token index 9.
It therefore cannot be used as a strict 64-token oracle against the stable
fused candidate. The divergent repeat result directory and the mixed repeat
queue log were moved to the recoverable system trash after diagnosis. The
first scalar result remains because it is a valid official-prefix control; the
two stable fused results are the acceptance sources.

## Automated correctness

Command:

```bash
/home/linke/miniconda3/envs/nano_moe_refactor/bin/python -m pytest -q \
  tests/test_file_config.py tests/test_eval_tpot_config.py \
  tests/test_bench_eval_workload_tpot.py \
  tests/test_run_eval_workload_tpot_suite.py \
  tests/test_draft_reroute_profile.py tests/test_cache_lut.py \
  --junitxml=results/model_defaults_20260905/targeted.xml
```

Actual result: `68 passed in 3.47s`, zero failures/errors. Coverage includes
model-profile resolution, flat `Config` construction, experiment-default-off
assertions, benchmark/suite defaults, compact artifact loading, and fused LUT
mapping/lifecycle semantics.

## Result locations and invalid-run cleanup

Valid raw evidence is under:

```text
results/model_defaults_20260901/
results/model_defaults_20260904/qwen_k6_*/
results/model_defaults_20260904/qwen_final_default/
results/model_defaults_20260904/qwen_greedy_default/
results/model_defaults_20260904/qwen_greedy_control/
results/model_defaults_20260904/deepseek_final_default/
results/model_defaults_20260904/deepseek_greedy_default/
results/model_defaults_20260904/deepseek_greedy_default_repeat/
results/model_defaults_20260905/targeted.xml
```

The first DeepSeek queue was stopped because outer `taskset 0-31` triggered
CPUInfer's measured 7--10x slow-affinity warning. The first Qwen launch found a
missing historical MMLU JSONL and produced zero requests. A subsequent Qwen
launch was stopped before measurement when its CPU set overlapped the running
DeepSeek job. Those logs and empty/invalid result trees were deleted before the
valid runs.

A hidden-GPU unit run exposed an auto-profile hardware-detection fixture issue,
and a suite test still assumed the former K12 default. Both tests were fixed;
their failed temporary outputs were deleted. The first targeted command in this
feature also named a nonexistent test file and produced a zero-test JUnit; that
JUnit was moved to trash and replaced by the passing file above. No known
invalid raw result source remains in the repository result tree.

Profiling and CACHED experiment modes did not participate in default selection
and make no production-performance claim here.
