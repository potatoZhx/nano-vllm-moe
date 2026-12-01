# Evaluation Workload TPOT Benchmark

- timestamp: `20260914_093637`
- model: `/data1/models/Qwen3-30B-A3B`
- request mode: `dataset`
- datasets: `mt_bench`
- optimized config: `k9_model_free_boundary`
- optimized env: `{'NANOVLLM_VERIFY_PREFETCH_RANK_MULTIPLIER': '1', 'NANOVLLM_VERIFY_DEFER_SEGMENT_METADATA': '1', 'NANOVLLM_VERIFY_BOUNDARY_PREFETCH_ASYNC': '0', 'NANOVLLM_GROUPED_GEMM_FIXED_QWEN3': '1'}`
- batch size: `1`
- output directory: `/home/linke/benchmark_outputs/qwen_svip_tuning_20260914/long512_global_search/svip_g10_k2_w1/mt_bench/qwen_dynamic_k_cache_update_adaptive_budget/mt_bench`
- warmup prompt: `Warmup request for verify layer profile.`
- real verify-bucket warmup: `True`
- decode driver: `generate`
- reset profile after warmup: `True`
- reset profile before request: `False`
- reset seed after warmup: `True`
- fail on output validation error: `True`
- profile collected: `True`
- engine profile: `True`

## Summary

| dataset | opt | B | alloc | seg | ratio | max out | ignore EOS | K | stop | vpb | rep | ok/sample | request TPOT ms | aggregate ms/tok | aggregate tok/s | P50 | P90 | P99 | prompt tok mean |
|:---|:---|---:|:---|---:|---:|---:|:---:|---:|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| mt_bench | k9_model_free_boundary | 1 | profile_weighted | 12 | 0.3125 | 512 | true | 9 | tpot | 32 | 0 | 8/8 | 22.444 | 22.444 | 44.650 | 22.357 | 23.380 | 24.764 | 38.9 |
