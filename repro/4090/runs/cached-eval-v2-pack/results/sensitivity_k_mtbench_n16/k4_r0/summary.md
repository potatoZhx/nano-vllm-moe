# Evaluation Workload TPOT Benchmark

- timestamp: `20260818_081055`
- model: `/data1/models/Qwen3-30B-A3B`
- request mode: `dataset`
- datasets: `mt_bench`
- optimized config: `none`
- optimized env: `{'NANOVLLM_VERIFY_PREFETCH_RANK_MULTIPLIER': '1', 'NANOVLLM_VERIFY_DEFER_SEGMENT_METADATA': '1', 'NANOVLLM_VERIFY_BOUNDARY_PREFETCH_ASYNC': '0'}`
- batch size: `1`
- output directory: `/home/linke/nano-vllm-moe/results/sensitivity_k_mtbench_n16/k4_r0`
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
| mt_bench | none | 1 | profile_weighted | 12 | 0.3125 | 512 | true | 4 | none | 4 | 0 | 16/16 | 28.127 | 28.127 | 35.717 | 27.550 | 30.261 | 33.438 | 54.8 |
