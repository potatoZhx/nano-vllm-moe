# Qwen3-30B-A3B TTFT/TPOT Smoke Test

- Date: 2026-06-17
- Model: `/data1/models/Qwen3-30B-A3B`
- Runtime environment: `conda activate ktransformers`
- Backend: Hugging Face Transformers in the installed `ktransformers` environment
- GPUs: 4 x NVIDIA GeForce RTX 4090
- Torch: `2.12.0+cu130`
- CUDA visible devices: `0,1,2,3`
- Dtype: `bfloat16`
- Device map: automatic layer sharding across 4 GPUs
- Max new tokens: 64
- Sampling: greedy (`do_sample=False`)

## Request

```text
请用中文用三句话介绍一下大语言模型推理中的TTFT和TPOT。
```

## Metrics

- Prompt tokens: 30
- Generated tokens: 64
- Wall time: 51.353358 s
- TTFT: 3.004006 s
- TPOT: 0.767443 s/token
- Decode throughput: 1.303 tokens/s
- Model load time: 112.998 s, not included in TTFT

## Model Output

```text
TTFT（Time to First Token）是指从用户发出请求到模型生成第一个词的时间，反映了模型的响应速度。TPOT（Time Per Output Token）是指生成每个后续词所需的时间，用于衡量模型的生成效率。这两项指标常用于评估大语言模型在实际应用中的性能表现
```

## Output Quality Observation

The response is meaningful and directly answers the request in Chinese. It correctly defines TTFT as the latency to first generated token and TPOT as the per-output-token generation time, then explains that both are used to evaluate inference performance.

The only visible quality issue is that the final sentence lacks closing punctuation, likely because the response stopped at the configured `max_new_tokens=64` limit.
