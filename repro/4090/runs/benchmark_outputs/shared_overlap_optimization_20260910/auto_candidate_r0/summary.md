# Evaluation Workload TPOT Benchmark

- timestamp: `20260910_130932`
- model: `/data1/models/DeepSeek-V2-Lite`
- request mode: `dataset`
- datasets: `mmlu_pro`
- optimized config: `deepseek_v2_lite_model_free_k9`
- optimized env: `{'NANOVLLM_VERIFY_PREFETCH_RANK_MULTIPLIER': '1', 'NANOVLLM_VERIFY_DEFER_SEGMENT_METADATA': '1', 'NANOVLLM_VERIFY_BOUNDARY_PREFETCH_ASYNC': '0', 'NANOVLLM_GROUPED_GEMM_FIXED_QWEN3': '1'}`
- batch size: `1`
- output directory: `/home/linke/benchmark_outputs/shared_overlap_optimization_20260910/auto_candidate_r0`
- warmup prompt: `Warmup request for verify layer profile.`
- real verify-bucket warmup: `True`
- decode driver: `generate`
- reset profile after warmup: `True`
- reset profile before request: `True`
- reset seed after warmup: `True`
- fail on output validation error: `True`
- profile collected: `True`
- engine profile: `True`

## Summary

| dataset | opt | B | alloc | seg | ratio | max out | ignore EOS | K | stop | vpb | rep | ok/sample | request TPOT ms | aggregate ms/tok | aggregate tok/s | P50 | P90 | P99 | prompt tok mean |
|:---|:---|---:|:---|---:|---:|---:|:---:|---:|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| mmlu_pro | deepseek_v2_lite_model_free_k9 | 1 | uniform | 12 | 0.6562 | 64 | true | 9 | tpot | 4 | 0 | 8/8 | 22.851 | 22.851 | 43.982 | 23.029 | 24.721 | 24.974 | 149.1 |
