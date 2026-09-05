#!/usr/bin/env bash
# Refactor baseline runner: small-scale k6_vpb4 / k12_transfer_step TPOT benchmarks.
#
# Mirrors the suite presets in scripts/run_eval_workload_tpot_suite.py with a
# reduced sample count (mmlu_pro validation, 24 samples) so a full baseline
# finishes quickly enough to gate every refactor phase.
#
# Usage: bash scripts/refactor_baseline.sh [k6|k12|both]
set -euo pipefail
cd "$(dirname "$0")/.."

PY="${NANO_MOE_REFACTOR_PYTHON:-/home/linke/miniconda3/envs/nano_moe_refactor/bin/python}"
export CUDA_VISIBLE_DEVICES="${REFACTOR_GPU:-2}"
CPU_LIST="${REFACTOR_CPU_LIST:-64-96}"
MODEL=/data1/models/Qwen3-30B-A3B
MMLU_JSONL="${REFACTOR_MMLU_JSONL:-results/k6_vpb4_eval_workloads_seed20260719_20260720/inputs/mmlu_pro_validation.jsonl}"
SEED=20260719
DIST_PORT_BASE="${REFACTOR_DIST_PORT_BASE:-37970}"
NUM_SAMPLES="${REFACTOR_BASELINE_SAMPLES:-24}"
OUT_ROOT="${REFACTOR_BASELINE_OUT_ROOT:-results/refactor_baseline}"
FUSED_CACHE_LUT_UPDATES="${REFACTOR_FUSED_CACHE_LUT_UPDATES:-true}"
PREDICTIVE_PHASE1_BUDGET="${REFACTOR_PREDICTIVE_PHASE1_BUDGET:-2}"
PREDICTIVE_PHASE1_RECENT_VERIFY="${REFACTOR_PREDICTIVE_PHASE1_RECENT_VERIFY:-true}"

COMMON=(
    --model-path "$MODEL"
    --dataset mmlu_pro
    --request-mode dataset
    --num-samples "$NUM_SAMPLES"
    --cache-ratios 0.3125
    --output-lens 512
    --segment-sizes 12
    --allocation-modes profile_weighted
    --slot-buckets 4
    --slot-max-bucket-ratio 2.0
    --slot-profile-csv artifacts/slot_profiles/unique_count_plot_summary_n1024.csv
    --kt-num-threads 16
    --kt-direct-backend avx2_bf16
    --verify-prefetch-max-per-boundary 4
    --verify-prefetch-rank-multiplier 1
    --predictive-phase1-budget "$PREDICTIVE_PHASE1_BUDGET"
    --predictive-phase1-recent-verify "$PREDICTIVE_PHASE1_RECENT_VERIFY"
    --fused-cache-lut-updates "$FUSED_CACHE_LUT_UPDATES"
    --decode-driver generate
    --reuse-engine-across-draft-lengths true
    --save-token-ids true
    --save-text true
    --reset-seed-after-warmup true
    --repeats 1
    --repeat-index-offset 0
    --fail-fast true
    --fail-on-output-validation-error true
    --skip-existing false
    --seed "$SEED"
    --dist-port-base "$DIST_PORT_BASE"
    --mmlu-pro-path "$MMLU_JSONL"
)

run_k6() {
    taskset --cpu-list "$CPU_LIST" "$PY" scripts/bench_eval_workload_tpot.py \
        "${COMMON[@]}" \
        --output-dir "$OUT_ROOT/k6_vpb4_mmlu24" \
        --optimized-config k6_decode \
        --max-draft-tokens-values 6 \
        --verify-cuda-graph-bucket-steps 3,5,7,10,13 \
        --draft-stop-policy none \
        --acceptance-predictor-enabled false \
        --gpu-memory-utilization 0.99 \
        --temperature 0.8 \
        --acceptance-strategy standard_sampling
}

run_k12() {
    taskset --cpu-list "$CPU_LIST" "$PY" scripts/bench_eval_workload_tpot.py \
        "${COMMON[@]}" \
        --output-dir "$OUT_ROOT/k12_transfer_step_mmlu24" \
        --optimized-config k12_transfer_step \
        --max-draft-tokens-values 12 \
        --verify-cuda-graph-bucket-steps 5,7,8,9,10,11,12,13 \
        --draft-stop-policy tpot \
        --draft-tpot-stop-rule transfer_aware_step \
        --draft-tpot-min-steps 6 \
        --draft-tpot-verify-model-mode active \
        --draft-tpot-verify-model-path results/transfer_v3_artifact_20260719/verify_cost_v3.json \
        --draft-tpot-uncertainty-scale 0.0 \
        --acceptance-predictor-enabled true \
        --collect-profile true \
        --save-profile-json true \
        --reset-profile-before-request true
}

WHAT="${1:-both}"
case "$WHAT" in
    k6) run_k6 ;;
    k12) run_k12 ;;
    both) run_k6 && run_k12 ;;
    *) echo "usage: $0 [k6|k12|both]" >&2; exit 2 ;;
esac
