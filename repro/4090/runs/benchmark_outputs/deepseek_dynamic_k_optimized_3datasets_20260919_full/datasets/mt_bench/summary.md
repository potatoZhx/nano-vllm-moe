# Evaluation Workload TPOT Benchmark

- timestamp: `20260919_084458`
- model: `/data1/models/DeepSeek-V2-Lite`
- request mode: `dataset`
- datasets: `mt_bench`
- optimized config: `deepseek_v2_lite_dynamic_k_direct`
- optimized env: `{'NANOVLLM_VERIFY_PREFETCH_RANK_MULTIPLIER': '1', 'NANOVLLM_VERIFY_DEFER_SEGMENT_METADATA': '1', 'NANOVLLM_VERIFY_BOUNDARY_PREFETCH_ASYNC': '0', 'NANOVLLM_GROUPED_GEMM_FIXED_QWEN3': '1'}`
- batch size: `1`
- output directory: `/home/linke/benchmark_outputs/deepseek_dynamic_k_optimized_3datasets_20260919_full/datasets/mt_bench`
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
| mt_bench | deepseek_v2_lite_dynamic_k_direct | 1 | uniform | 12 | 0.6562 | 512 | true | 6 | tpot | 24 | 0 | 80/80 | 16.901 | 16.901 | 59.492 | 16.770 | 18.426 | 19.462 | 75.9 |
