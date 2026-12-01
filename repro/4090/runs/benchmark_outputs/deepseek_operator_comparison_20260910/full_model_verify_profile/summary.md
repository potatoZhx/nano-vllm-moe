# Evaluation Workload TPOT Benchmark

- timestamp: `20260910_090050`
- model: `/data1/models/DeepSeek-V2-Lite`
- request mode: `per_layer_slots`
- datasets: `per_layer_slots`
- optimized config: `deepseek_v2_lite_fixed_k4`
- optimized env: `{'NANOVLLM_VERIFY_PREFETCH_RANK_MULTIPLIER': '1', 'NANOVLLM_VERIFY_DEFER_SEGMENT_METADATA': '1', 'NANOVLLM_VERIFY_BOUNDARY_PREFETCH_ASYNC': '0', 'NANOVLLM_GROUPED_GEMM_FIXED_QWEN3': '1'}`
- batch size: `1`
- output directory: `/home/linke/benchmark_outputs/deepseek_operator_comparison_20260910/full_model_verify_profile`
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
| per_layer_slots | deepseek_v2_lite_fixed_k4 | 1 | uniform | 12 | 0.6562 | 64 | true | 8 | none | 4 | 0 | 1/1 | 23.169 | 23.169 | 43.161 | 23.169 | 23.169 | 23.169 | 73.0 |
