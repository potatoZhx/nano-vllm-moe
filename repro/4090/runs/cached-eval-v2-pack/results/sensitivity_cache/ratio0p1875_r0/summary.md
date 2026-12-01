# Evaluation Workload TPOT Benchmark

- timestamp: `20260817_020615`
- model: `/data1/models/Qwen3-30B-A3B`
- request mode: `dataset`
- datasets: `mmlu_pro`
- optimized config: `none`
- optimized env: `{'NANOVLLM_VERIFY_PREFETCH_RANK_MULTIPLIER': '1', 'NANOVLLM_VERIFY_DEFER_SEGMENT_METADATA': '1', 'NANOVLLM_VERIFY_BOUNDARY_PREFETCH_ASYNC': '0'}`
- batch size: `1`
- output directory: `/home/linke/nano-vllm-moe/results/sensitivity_cache/ratio0p1875_r0`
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
| mmlu_pro | none | 1 | profile_weighted | 12 | 0.1875 | 512 | true | 12 | none | 4 | 0 | 70/70 | 51.122 | 51.122 | 20.105 | 51.522 | 58.901 | 65.093 | 138.9 |
