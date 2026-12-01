#!/usr/bin/env bash
# Qwen3-30B-A3B TPOT benchmark (paper §4.1 main setup).
#
# Shared runtime with DeepSeek runs:
#   threads=16, taskset=32-63, batch_size=1 (serial prompts in bench script)
#
# Usage:
#   CUDA_VISIBLE_DEVICES=0 ./scripts/run_bench_qwen.sh
#   CUDA_VISIBLE_DEVICES=0 ./scripts/run_bench_qwen.sh --dataset humaneval --limit 8
#   CUDA_VISIBLE_DEVICES=0 ./scripts/run_bench_qwen.sh suite

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-$ROOT/.venv/bin/python}"
BINARY="${BINARY:-$ROOT/build-qwen/bin/llama-speculative}"

if [[ ! -x "$BINARY" && -x "$ROOT/build/bin/llama-speculative" ]]; then
    # Fallback to legacy single build dir (Qwen dimensions).
    BINARY="$ROOT/build/bin/llama-speculative"
fi

COMMON=(
    --binary "$BINARY"
    --model /data1/models/Qwen3-30B-A3B-gguf.gguf
    --draft-model /data1/models/Qwen3-4B-Q8_0.gguf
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
