# DeepSeek-V2-Lite CPU-experts acceptance

Date: 2026-08-30 UTC

## Command

```bash
PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/linke/miniconda3/envs/ktransformers/bin/python \
  sosp25-ae/ktransformers-utils/run_deepseek_v2_lite_cpu_experts_dataset_tpot_suite.py \
  --dataset humaneval \
  --offset 7 \
  --limit 1 \
  --max-new-tokens 64 \
  --no-sample \
  --output-dir benchmark_outputs/ktransformers_deepseek_v2_lite_cpu_experts_acceptance_final_20260830
```

The model path and rule path used their script defaults:

- Model: `/data1/models/DeepSeek-V2-Lite`
- Rule: `sosp25-ae/ktransformers-utils/DeepSeek-V2-Lite-serve-bf16-cpu-experts.yaml`
- Prompt format: `raw` (the supplied checkpoint is the base completion model, not the Chat checkpoint)
- Request batch size: 1
- CUDA Graph: enabled, capture step 2

## End-to-end result

- Dataset/sample: `humaneval` / `HumanEval_7`
- Process status: `ok` (exit code 0)
- Prompt tokens: 102
- Generated tokens: 64
- TTFT: 601.060 ms
- Stable graph-replay TPOT: **33.412 ms/token**
- Stable throughput: **29.930 token/s**
- TPOT including graph capture/warm-up: 40.424 ms/token

The generated function body was:

```python
return [s for s in strings if substring in s]
```

It compiled successfully and passed the official HumanEval `check()` tests for
`filter_by_substring`.

## Qwen3 comparison

The existing Qwen3-30B-A3B result for the same `HumanEval_7` sample reports
52.079 ms/token (stable graph replay) and 19.201 token/s. DeepSeek-V2-Lite is
therefore **35.8% lower in TPOT** on this request. Its 33.412 ms/token is also
41.1% below the existing Qwen3 full-HumanEval mean of 56.718 ms/token.
