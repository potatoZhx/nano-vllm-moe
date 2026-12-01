#!/usr/bin/env bash
set -euo pipefail
experiment_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo_root=$(git -C "$experiment_dir" rev-parse --show-toplevel)
cd "$repo_root"
export CUDA_VISIBLE_DEVICES=${GPU:-0}
export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1
python_bin=${PYTHON:-"$repo_root/experiments/prefetch_pipeline/runs/20260911_0218/.venv/bin/python"}
output_dir=${OUTPUT_DIR:-"$experiment_dir/results_k4_$(date -u +%Y%m%d_%H%M%S)"}
"$python_bin" "$experiment_dir/run.py" --output "$output_dir"
