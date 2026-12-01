#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
task_python="$(pwd)/../runs/20260911_0218/.venv/bin/python"
task_output="${1:-results}"
mkdir "$task_output"
"$task_python" smoke_native.py > "$task_output/smoke.log" 2>&1
for task_mode in off on; do
    nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none \
        --cuda-graph-trace=node --capture-range=cudaProfilerApi --capture-range-end=stop \
        --force-overwrite=false --output="$task_output/$task_mode" \
        "$task_python" run.py --mode "$task_mode" --output "$task_output" \
        > "$task_output/$task_mode.log" 2>&1
    nsys export --type=sqlite --output="$task_output/$task_mode.sqlite" \
        "$task_output/$task_mode.nsys-rep" > "$task_output/${task_mode}_export.log" 2>&1
done
"$task_python" analyze.py "$task_output"
