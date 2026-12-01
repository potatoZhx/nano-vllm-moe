#!/usr/bin/env bash
# DeepSeek-V2-Lite TPOT benchmark (paper §4.2 Table 3 compatibility setup).
#
# Paper: target DeepSeek-V2-Lite + int4 draft, gamma=8, n=512, batch=1.
# Runtime pinned same as Qwen: threads=16, taskset=32-63.
#
# Prerequisites:
#   1. ./scripts/build_moe_spac_variant.sh deepseek
#   2. Convert HF weights to GGUF (target f16, draft Q4_K_M):
#        python convert_hf_to_gguf.py /data1/models/DeepSeek-V2-Lite \
#          --outtype f16 --outfile /data1/models/DeepSeek-V2-Lite-f16.gguf
#        ./build-deepseek/bin/llama-quantize \
#          /data1/models/DeepSeek-V2-Lite-f16.gguf \
#          /data1/models/DeepSeek-V2-Lite-Q4_K_M.gguf Q4_K_M
#
# OOM (do NOT quantize target f16; draft must stay on GPU, no -ngld 0):
#   convert_hf_to_gguf.py DeepseekV2Model: data_stack *4 ~= 17%% expert cache (paper Fig.5;
#   *8 hits the 21%% OOM bound once the int4 draft is also on GPU).
#
# Usage:
#   CUDA_VISIBLE_DEVICES=0 ./scripts/run_bench_deepseek.sh --dataset humaneval --limit 8
#   CUDA_VISIBLE_DEVICES=0 ./scripts/run_bench_deepseek.sh suite --dataset mt_bench --dataset humaneval

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-$ROOT/.venv/bin/python}"
BINARY="${BINARY:-$ROOT/build-deepseek/bin/llama-speculative}"

TARGET_GGUF="${TARGET_GGUF:-/data1/models/DeepSeek-V2-Lite-f16-cache4.gguf}"
DRAFT_GGUF="${DRAFT_GGUF:-/data1/models/DeepSeek-V2-Lite-Q4_K_M.gguf}"

if [[ ! -x "$BINARY" ]]; then
    echo "missing $BINARY — run: ./scripts/build_moe_spac_variant.sh deepseek" >&2
    exit 1
fi
for f in "$TARGET_GGUF" "$DRAFT_GGUF"; do
    if [[ ! -f "$f" ]]; then
        echo "missing model file: $f (see script header for conversion steps)" >&2
        exit 1
    fi
done

COMMON=(
    --binary "$BINARY"
    --model "$TARGET_GGUF"
    --draft-model "$DRAFT_GGUF"
    --override-tensor '\.ffn_(up|down|gate)_exps=CPU'
    --taskset 32-63
    --threads-env 16
    --draft 8
    --n-predict 512
    --ctx-size 4096
    --seed 8
    --timeout 900
)

if [[ "${1:-}" == "suite" ]]; then
    shift
    exec "$PYTHON" "$ROOT/scripts/run_tpot_benchmarks.py" \
        --python "$PYTHON" \
        --benchmark-script "$ROOT/scripts/bench_speculative_tpot.py" \
        "$@" \
        -- "${COMMON[@]}" "$@"
fi

exec "$PYTHON" "$ROOT/scripts/bench_speculative_tpot.py" "${COMMON[@]}" "$@"
