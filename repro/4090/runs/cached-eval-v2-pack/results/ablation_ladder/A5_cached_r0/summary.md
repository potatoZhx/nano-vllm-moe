# Evaluation Workload TPOT Benchmark

- timestamp: `20260816_180912`
- model: `/data1/models/Qwen3-30B-A3B`
- request mode: `dataset`
- datasets: `mmlu_pro`
- optimized config: `k12_transfer_step`
- optimized env: `{'NANOVLLM_VERIFY_PREFETCH_RANK_MULTIPLIER': '1', 'NANOVLLM_VERIFY_DEFER_SEGMENT_METADATA': '1', 'NANOVLLM_VERIFY_BOUNDARY_PREFETCH_ASYNC': '0', 'NANOVLLM_GROUPED_GEMM_FIXED_QWEN3': '1'}`
- batch size: `1`
- output directory: `/home/linke/nano-vllm-moe/results/ablation_ladder/A5_cached_r0`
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
| mmlu_pro | k12_transfer_step | 1 | profile_weighted | 12 | 0.3125 | 512 | true | 12 | tpot | 4 | 0 | 70/70 | 31.440 | 31.440 | 32.023 | 31.534 | 34.340 | 39.176 | 138.9 |
