#!/usr/bin/env bash
set -euo pipefail
run_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo_root=$(git -C "$run_root" rev-parse --show-toplevel)
cd "$repo_root"
export PYTHON="$run_root/.venv/bin/python"
export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1
export MPLCONFIGDIR="$run_root/.mplconfig"
export GPU=${GPU:-0}
export OUTPUT_DIR=${OUTPUT_DIR:-"$run_root/output_$(date -u +%Y%m%d_%H%M%S)"}
export CUDA_VISIBLE_DEVICES="$GPU"
"$PYTHON" "$run_root/run_auto.py" \
  --model /data1/models/Qwen3-30B-A3B --config auto \
  --prompt-file "$run_root/source_snapshot/files/scripts/prefetch_pipeline/prompt.txt" \
  --round-index 2 --output-tokens 64 --seed 42 --output "$OUTPUT_DIR"
"$PYTHON" "$run_root/source_snapshot/files/scripts/prefetch_pipeline/plot.py" \
  --input "$OUTPUT_DIR/pipeline.json" --output "$OUTPUT_DIR/figure"
echo "Results: $OUTPUT_DIR"
