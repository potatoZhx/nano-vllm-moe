# Qwen3-30B-A3B English TTFT/TPOT Smoke Test

- Date: 2026-06-17
- Model: `/data1/models/Qwen3-30B-A3B`
- Runtime environment: `conda activate ktransformers`
- Backend: Hugging Face Transformers in the installed `ktransformers` environment
- GPUs: 4 x NVIDIA GeForce RTX 4090
- Torch: `2.12.0+cu130`
- CUDA visible devices: `0,1,2,3`
- Dtype: `bfloat16`
- Device map: automatic layer sharding across 4 GPUs
- Max new tokens: 128
- Sampling: greedy (`do_sample=False`)

## Request

```text
Answer in English only. In exactly three concise sentences, explain what TTFT and TPOT measure in large language model inference, why they matter for production serving, and one practical way to improve each metric.
```

## Metrics

- Prompt tokens: 53
- Generated tokens: 75
- Wall time: 58.268089 s
- TTFT: 1.736316 s
- TPOT: 0.763936 s/token
- Decode throughput: 1.309 tokens/s
- Model load time: 18.171 s, not included in TTFT

## Model Output

```text
TTFT measures the time it takes for a large language model to generate the first token after a request is made, indicating initial responsiveness. TPOT measures the time taken to generate each subsequent token, reflecting ongoing throughput and efficiency. Lower TTFT improves user experience, while lower TPOT enhances overall system performance; optimizing model size and using efficient decoding strategies can improve both metrics.
```

## Output Quality Observation

The response follows the English-only instruction and gives exactly three sentences. It correctly defines TTFT and TPOT, explains why they matter for production serving, and provides a practical optimization direction. The answer is coherent and complete for a smoke test.
