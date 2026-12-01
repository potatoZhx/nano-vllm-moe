#!/usr/bin/env bash
# Local three-dataset baseline. See docs/optimize_ops/qwen_best_20260911.md.
set -euo pipefail

repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"
bench_python="${QWEN_BENCH_PYTHON:-/home/linke/miniconda3/envs/nano_moe_refactor/bin/python}"
output_root="${QWEN_BENCH_OUTPUT:-$repo_root/results/qwen_best_20260911_$(date -u +%Y%m%d_%H%M%S)}"
mmlu_path="${QWEN_BENCH_MMLU_PATH:-/home/linke/nano-vllm-moe-unified/results/cached/e1_e5_smoke_20260831/inputs/mmlu_pro_validation.jsonl}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-2}"

dry_run=()
if [[ "${1:-}" == "--dry-run" ]]; then
    dry_run=(--dry-run)
    shift
fi
if [[ $# -eq 0 ]]; then
    set -- mmlu_pro mt_bench humaneval
fi
for dataset in "$@"; do
    case "$dataset" in
        mmlu_pro|mt_bench|humaneval) ;;
        *) echo "Unsupported dataset: $dataset" >&2; exit 2 ;;
    esac
done

failed=0
for dataset in "$@"; do
    command=(
        taskset --cpu-list "${QWEN_BENCH_CPU_LIST:-64-96}"
        "$bench_python" scripts/bench_eval_workload_tpot.py
        --model-path /data1/models/Qwen3-30B-A3B
        --engine-config configs/experiments/qwen_best_20260911.toml
        --optimized-config k9_model_free_boundary
        --acceptance-model-free-expert-policy depth_safe_hedge
        --acceptance-model-free-online-prior-alpha 0.8991537376586742
        --acceptance-model-free-online-prior-weight 32.0
        --acceptance-model-free-signal-interval 3
        --draft-tpot-model-free-route-cost-feature joint_work
        --draft-tpot-model-free-route-cost-mode active
        --dataset "$dataset" --request-mode dataset
        --mmlu-pro-path "$mmlu_path"
        --num-samples "${QWEN_BENCH_NUM_SAMPLES:-all}"
        --sample-offset "${QWEN_BENCH_SAMPLE_OFFSET:-0}"
        --output-lens "${QWEN_BENCH_OUTPUT_TOKENS:-512}"
        --cache-ratios 0.3125 --max-draft-tokens-values 9
        --allocation-modes profile_weighted --segment-sizes 12
        --verify-cuda-graph-bucket-steps 2,3,4,5,6,7,8,9,10
        --batch-size 1 --max-model-len 8192 --max-num-batched-tokens 16384
        --kt-num-threads 16 --kt-direct-backend avx2_bf16
        --temperature 0.8 --top-k 0 --top-p 1.0
        --acceptance-strategy standard_sampling --decode-driver generate
        --warmup-verify-buckets true --reset-seed-after-warmup true
        --collect-profile true --engine-profile true --engine-profile-cuda-sync false
        --save-profile-json true --save-token-ids true --save-text true
        --fail-fast true --fail-on-output-validation-error true --skip-existing false
        --seed 20260719 --dist-port-base "${QWEN_BENCH_DIST_PORT:-59210}"
        --output-dir "$output_root/$dataset"
        "${dry_run[@]}"
    )
    printf 'Running:'
    printf ' %q' "${command[@]}"
    printf '\n'
    if "${command[@]}"; then
        echo "Completed: $dataset"
    else
        code=$?
        echo "Failed: $dataset (exit $code); continuing remaining datasets" >&2
        failed=1
    fi
done
echo "Results: $output_root"
exit "$failed"
