#!/usr/bin/env bash
# Three-dataset workload; defaults to the selected incremental publication design.
set -euo pipefail

repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"
bench_python="${QWEN_BENCH_PYTHON:-/home/linke/miniconda3/envs/nano_moe_refactor/bin/python}"
output_root="${QWEN_BENCH_OUTPUT:-$repo_root/results/qwen_cache_update_20260912_$(date -u +%Y%m%d_%H%M%S)}"
mmlu_path="${QWEN_BENCH_MMLU_PATH:-/home/linke/nano-vllm-moe-unified/results/cached/e1_e5_smoke_20260831/inputs/mmlu_pro_validation.jsonl}"
acceptance_source="${QWEN_BENCH_ACCEPTANCE_SOURCE:-svip_entropy}"
entropy_gamma="${QWEN_BENCH_ENTROPY_GAMMA:-0.2}"
svip_mode="${QWEN_BENCH_SVIP_MODE:-reroute_entropy}"
route_kl_scale="${QWEN_BENCH_ROUTE_KL_SCALE:-1.25}"
dynamic_k_min_steps="${QWEN_BENCH_DYNAMIC_K_MIN_STEPS:-1}"
forecast_window="${QWEN_BENCH_FORECAST_WINDOW:-3}"
signal_interval="${QWEN_BENCH_SIGNAL_INTERVAL:-1}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-2}"

dry_run=()
if [[ "${1:-}" == "--dry-run" ]]; then
    dry_run=(--dry-run)
    shift
fi
engine_profile="${1:-qwen_cache_update_packed_slab_snapshots_incremental}"
if [[ $# -gt 0 ]]; then
    shift
fi
engine_config="configs/experiments/$engine_profile.toml"
if [[ ! -f "$engine_config" ]]; then
    echo "Missing experiment profile: $engine_config" >&2
    exit 2
fi
if [[ $# -eq 0 ]]; then
    set -- mmlu_pro mt_bench humaneval
fi
# Match the formal ABBA harness: these benchmark CLI options otherwise override
# the corresponding engine-profile values.
profile_override_text="$("$bench_python" - "$engine_config" <<'CONFIG_PY'
import sys, tomllib
from pathlib import Path
values = tomllib.loads(Path(sys.argv[1]).read_text())["values"]
for field, option in {"cache_strategy": "--cache-strategy",
                      "prefetch_max_inflight": "--prefetch-max-inflight",
                      "prefetch_step_budget": "--prefetch-step-budget",
                      "draft_prefetch_max_per_boundary": "--draft-prefetch-max-per-boundary",
                      "draft_prefetch_visible_budget_ms": "--draft-prefetch-visible-budget-ms",
                      "verify_prefetch_max_per_boundary": "--verify-prefetch-max-per-boundary"}.items():
    if field in values:
        print(option)
        print(values[field])
CONFIG_PY
)"
profile_overrides=()
if [[ -n "$profile_override_text" ]]; then
    mapfile -t profile_overrides <<< "$profile_override_text"
fi
benchmark_entry="experiments/cache_update_optimization_20260911/benchmark_entry.py"
capacity_args=(--kv-block-cap "${QWEN_BENCH_KV_BLOCK_CAP:-25}")
if [[ ${#dry_run[@]} -gt 0 ]]; then
    # The capture wrapper records CUDA memory after the runner returns. Validate
    # cases through the underlying CLI so a dry run never invokes that callback.
    benchmark_entry="scripts/bench_eval_workload_tpot.py"
    capacity_args=()
    echo "Dry run: validates cases only; actual runs use the capture wrapper and KV cap ${QWEN_BENCH_KV_BLOCK_CAP:-25}."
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
        "$bench_python" "$benchmark_entry"
        --model-path /data1/models/Qwen3-30B-A3B
        --engine-config "$engine_config"
        --optimized-config k9_model_free_boundary
        --acceptance-model-free-source "$acceptance_source"
        --acceptance-model-free-entropy-gamma "$entropy_gamma"
        --acceptance-model-free-svip-mode "$svip_mode"
        --acceptance-model-free-route-kl-scale "$route_kl_scale"
        --acceptance-model-free-expert-policy depth_safe_hedge
        --acceptance-model-free-online-prior-alpha 0.8991537376586742
        --acceptance-model-free-online-prior-weight 32.0
        --acceptance-model-free-signal-interval "$signal_interval"
        --draft-tpot-min-steps "$dynamic_k_min_steps"
        --draft-tpot-model-free-forecast-window "$forecast_window"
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
        --output-dir "$output_root/$engine_profile/$dataset"
        "${profile_overrides[@]}" "${capacity_args[@]}" "${dry_run[@]}"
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
