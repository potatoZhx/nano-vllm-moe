# Evaluation Workload TPOT Benchmark

- timestamp: `20260915_034900`
- model: `/data1/models/DeepSeek-V2-Lite`
- request mode: `dataset`
- datasets: `mmlu_pro`
- optimized config: `deepseek_v2_lite_dynamic_k_direct`
- optimized env: `{'NANOVLLM_VERIFY_PREFETCH_RANK_MULTIPLIER': '1', 'NANOVLLM_VERIFY_DEFER_SEGMENT_METADATA': '1', 'NANOVLLM_VERIFY_BOUNDARY_PREFETCH_ASYNC': '0', 'NANOVLLM_GROUPED_GEMM_FIXED_QWEN3': '1'}`
- batch size: `1`
- output directory: `/home/linke/benchmark_outputs/deepseek_dynamic_k_direct_default_20260915_full/datasets/mmlu_pro`
- warmup prompt: `Warmup request for verify layer profile.`
- real verify-bucket warmup: `False`
- decode driver: `generate`
- reset profile after warmup: `True`
- reset profile before request: `False`
- reset seed after warmup: `True`
- fail on output validation error: `True`
- profile collected: `False`
- engine profile: `False`

## Summary

| dataset | opt | B | alloc | seg | ratio | max out | ignore EOS | K | stop | vpb | rep | ok/sample | request TPOT ms | aggregate ms/tok | aggregate tok/s | P50 | P90 | P99 | prompt tok mean |
|:---|:---|---:|:---|---:|---:|---:|:---:|---:|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| mmlu_pro | deepseek_v2_lite_dynamic_k_direct | 1 | uniform | 12 | 0.6562 | 512 | true | 6 | tpot | 24 | 0 | 70/70 | 19.358 | 19.358 | 51.992 | 19.306 | 21.645 | 22.309 | 146.4 |
