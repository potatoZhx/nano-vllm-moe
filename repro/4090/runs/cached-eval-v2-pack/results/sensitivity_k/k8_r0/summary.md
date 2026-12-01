# Evaluation Workload TPOT Benchmark

- timestamp: `20260817_151444`
- model: `/data1/models/Qwen3-30B-A3B`
- request mode: `dataset`
- datasets: `mmlu_pro`
- optimized config: `none`
- optimized env: `{'NANOVLLM_VERIFY_PREFETCH_RANK_MULTIPLIER': '1', 'NANOVLLM_VERIFY_DEFER_SEGMENT_METADATA': '1', 'NANOVLLM_VERIFY_BOUNDARY_PREFETCH_ASYNC': '0'}`
- batch size: `1`
- output directory: `/home/linke/nano-vllm-moe/results/sensitivity_k/k8_r0`
- warmup prompt: `Warmup request for verify layer profile.`
- decode driver: `generate`
- reset profile after warmup: `True`
- reset profile before request: `True`
- reset seed after warmup: `True`
- fail on output validation error: `True`
- profile collected: `True`
- engine profile: `False`

## Summary

| dataset | opt | B | alloc | seg | ratio | max out | ignore EOS | K | stop | vpb | rep | ok/sample | request TPOT ms | aggregate ms/tok | aggregate tok/s | P50 | P90 | P99 | prompt tok mean |
|:---|:---|---:|:---|---:|---:|---:|:---:|---:|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| mmlu_pro | none | 1 | profile_weighted | 12 | 0.3125 | 512 | true | 8 | none | 4 | 0 | 70/70 | 29.725 | 29.725 | 33.820 | 29.487 | 32.532 | 35.151 | 138.9 |
