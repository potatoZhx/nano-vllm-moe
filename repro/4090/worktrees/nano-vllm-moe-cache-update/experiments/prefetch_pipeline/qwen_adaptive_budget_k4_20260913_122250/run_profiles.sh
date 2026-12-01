#!/usr/bin/env bash
set -euo pipefail
task_here="$(cd "$(dirname "$0")" && pwd)"
task_root="$(cd "$task_here/../../.." && pwd)"
task_python=/home/linke/nano-vllm-moe-unified/experiments/prefetch_pipeline/runs/20260911_0218/.venv/bin/python
cd "$task_root"
export CUDA_VISIBLE_DEVICES=2
mkdir "$task_here/profile"
taskset --cpu-list 64-96 "$task_python" "$task_here/smoke_native.py" > "$task_here/profile/native_smoke.log" 2>&1
for task_mode in off on; do
    task_gpu_state="$(nvidia-smi --id=2 --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits)"
    test "${task_gpu_state%%,*}" -lt 100
    printf '%s\n' "$task_gpu_state" > "$task_here/profile/${task_mode}_gpu_before.txt"
    nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none --cuda-graph-trace=node \
        --capture-range=cudaProfilerApi --capture-range-end=stop --force-overwrite=false \
        --output="$task_here/profile/$task_mode" \
        taskset --cpu-list 64-96 "$task_python" "$task_here/profile_run.py" \
        --mode "$task_mode" --output "$task_here/profile" > "$task_here/profile/$task_mode.log" 2>&1
    nsys export --type=sqlite --output="$task_here/profile/$task_mode.sqlite" \
        "$task_here/profile/$task_mode.nsys-rep" > "$task_here/profile/${task_mode}_export.log" 2>&1
done
"$task_python" "$task_here/analyze_results.py" > "$task_here/profile/analyze.log" 2>&1
"$task_python" "$task_here/plot.py" > "$task_here/plot.log" 2>&1
"$task_python" "$task_here/summarize_profile.py" > "$task_here/profile/comparison.log" 2>&1
"$task_python" "$task_here/analyze_boundary.py" > "$task_here/profile/boundary.log" 2>&1
"$task_python" "$task_here/plot_adaptation.py" > "$task_here/profile/adaptation.log" 2>&1
