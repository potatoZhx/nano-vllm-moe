#!/usr/bin/env bash
set -euo pipefail
task_here="$(cd "$(dirname "$0")" && pwd)"
task_root="$(cd "$task_here/../../../.." && pwd)"
task_python="$task_root/experiments/prefetch_pipeline/runs/20260911_0218/.venv/bin/python"
task_out="${1:-$task_here/replay_$(date -u +%Y%m%d_%H%M%S)}"
mkdir "$task_out"
task_out="$(cd "$task_out" && pwd)"
mkdir "$task_out/diagnostic"
cd "$task_root"
nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none \
  --cuda-graph-trace=node --capture-range=cudaProfilerApi --capture-range-end=stop \
  --force-overwrite=false --output="$task_out/diagnostic/on" \
  "$task_python" "$task_here/run.py" --mode on --output "$task_out/diagnostic" \
  > "$task_out/diagnostic/on.log" 2>&1
nsys export --type=sqlite --output="$task_out/diagnostic/on.sqlite" \
  "$task_out/diagnostic/on.nsys-rep" > "$task_out/diagnostic/export.log" 2>&1
"$task_python" "$task_here/analyze_attribution.py" "$task_out/diagnostic" \
  > "$task_out/diagnostic/analyze.log" 2>&1
"$task_python" "$task_here/plot.py" --diagnostic-dir "$task_out/diagnostic" \
  --output "$task_out/plots" > "$task_out/plot.log" 2>&1
cat > "$task_out/README.md" <<'EOF'
# Prefetch attribution rerun

This is a separate diagnostic rerun using the same fixed-K=4 settings.
See `diagnostic/attribution_summary.json` and `diagnostic/acceptance_validation.json`
for this run's actual counts; source-report example numbers may differ.
Open `plots/timeline_corrected.html` for the full phase and batch timeline.
EOF
