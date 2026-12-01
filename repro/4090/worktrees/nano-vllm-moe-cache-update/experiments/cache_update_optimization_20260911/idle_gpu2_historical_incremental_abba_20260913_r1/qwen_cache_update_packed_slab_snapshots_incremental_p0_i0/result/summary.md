# Evaluation Workload TPOT Benchmark

- timestamp: `20260913_005816`
- model: `/data1/models/Qwen3-30B-A3B`
- request mode: `dataset`
- datasets: `mmlu_pro`
- optimized config: `k9_model_free_boundary`
- optimized env: `{'NANOVLLM_VERIFY_PREFETCH_RANK_MULTIPLIER': '1', 'NANOVLLM_VERIFY_DEFER_SEGMENT_METADATA': '1', 'NANOVLLM_VERIFY_BOUNDARY_PREFETCH_ASYNC': '0', 'NANOVLLM_GROUPED_GEMM_FIXED_QWEN3': '1'}`
- batch size: `1`
- output directory: `/home/linke/nano-vllm-moe-cache-update/experiments/cache_update_optimization_20260911/idle_gpu2_historical_incremental_abba_20260913_r1/qwen_cache_update_packed_slab_snapshots_incremental_p0_i0/result`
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
| mmlu_pro | k9_model_free_boundary | 1 | profile_weighted | 12 | 0.3125 | 128 | true | 9 | tpot | 4 | 0 | 8/8 | 24.814 | 24.814 | 40.426 | 24.800 | 26.452 | 27.487 | 107.0 |
