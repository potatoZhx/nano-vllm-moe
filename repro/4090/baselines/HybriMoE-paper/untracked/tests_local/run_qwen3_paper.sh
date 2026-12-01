#!/usr/bin/env bash
set -euo pipefail
output_dir=${1:?Pass a fresh output directory}
cache_size=${2:-48}
export CUDA_VISIBLE_DEVICES=2 OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16
export PYTORCH_ALLOC_CONF=expandable_segments:True
exec /home/linke/miniconda3/envs/baseline_hybrimoe/bin/python \
 /home/linke/HybriMoE-paper/tests_local/bench_qwen3_paper.py \
 --cache-size "$cache_size" --prefetch-size 0 --no-cuda-graph \
 --dataset all --mmlu-split validation \
 --mmlu-jsonl /home/linke/benchmark_outputs/deepseek_full_parallel_20260909T105959Z/mmlu_pro_validation.jsonl \
 --limit 1 --max-new-tokens 512 --no-sample --chat-template \
 --cpu-infer-threads 16 --cpu-affinity 64-95 --cuda-visible-devices 2 \
 --output-dir "$output_dir"
