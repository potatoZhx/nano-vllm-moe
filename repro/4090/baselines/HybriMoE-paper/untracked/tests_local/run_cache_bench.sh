#!/usr/bin/env bash
set -euo pipefail
cache_size=${1:-64}
output_dir=${2:?Pass a fresh output directory}
export CUDA_VISIBLE_DEVICES=2 OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16
exec /home/linke/miniconda3/envs/baseline_hybrimoe/bin/python \
 /home/linke/HybriMoE-paper/tests_local/bench_paper.py \
 --model-path /data1/models/DeepSeek-V2-Lite \
 --gguf-path /home/linke/benchmark_outputs/hybrimoe_paper_worktree_20260910/weights \
 --rule-file /home/linke/HybriMoE-paper/ktransformers/optimize/optimize_rules/DeepSeek-V2-Chat-gpu.yaml \
 --cache-size "$cache_size" --prefetch-size 0 --no-cuda-graph \
 --dataset all --mmlu-split validation \
 --mmlu-jsonl /home/linke/benchmark_outputs/deepseek_full_parallel_20260909T105959Z/mmlu_pro_validation.jsonl \
 --limit 1 --max-new-tokens 512 --no-sample --no-chat-template \
 --cpu-infer-threads 16 --cpu-affinity 64-95 --cuda-visible-devices 2 \
 --output-dir "$output_dir"
