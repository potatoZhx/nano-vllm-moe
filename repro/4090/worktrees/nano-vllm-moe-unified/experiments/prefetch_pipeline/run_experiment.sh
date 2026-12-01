#!/usr/bin/env bash
set -euo pipefail
bundle_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo_root=$(cd -- "$bundle_dir/../.." && pwd)
cd "$repo_root"
python_bin=${PYTHON:-/home/linke/miniconda3/envs/nano_moe_refactor/bin/python}
output_dir=${OUTPUT_DIR:-results/prefetch_pipeline_$(date +%Y%m%d_%H%M%S)}
export CUDA_VISIBLE_DEVICES=${GPU:-0}
"$python_bin" -c 'import torch, matplotlib' || { echo 'Missing dependency; see RUN_ON_4090.md' >&2; exit 1; }
args=(--model "${MODEL:-/data1/models/Qwen3-30B-A3B}" --config "${CONFIG:-auto}"
      --prompt-file "${PROMPT_FILE:-$bundle_dir/files/scripts/prefetch_pipeline/prompt.txt}"
      --k "${K:-4}" --round-index "${ROUND_INDEX:-2}" --output-tokens "${OUTPUT_TOKENS:-64}"
      --output "$output_dir")
if [[ -n "${OVERRIDES_JSON:-}" ]]; then args+=(--overrides "$OVERRIDES_JSON"); fi
"$python_bin" "$bundle_dir/files/scripts/prefetch_pipeline/run.py" "${args[@]}"
"$python_bin" "$bundle_dir/files/scripts/prefetch_pipeline/plot.py" --input "$output_dir/pipeline.json" --output "$output_dir/figure"
echo "Results: $repo_root/$output_dir"
