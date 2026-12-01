#!/bin/bash
# CACHED evaluation driver: full experiment sequence for experiment_design_v2.md.
# Phases: E5 ladder (MMLU-Pro) -> A5 mechanism run (mt_bench+humaneval)
#         -> E6 cache sweep -> E6 K sweep.
# Every phase re-checks the resource guard (idle GPU 2, idle CPUs 64-96) before
# each individual run and waits until the machine is free.
set -uo pipefail
cd /home/linke/nano-vllm-moe

LOG=results/exp_driver.log
{
run() {
  echo "=== [driver] PHASE: $1 ($(date +%F\ %T)) ==="
  shift
  "$@"
  rc=$?
  if [ $rc -ne 0 ]; then
    echo "=== [driver] PHASE FAILED rc=$rc ($(date +%F\ %T)) ==="
    exit $rc
  fi
}

run "E5 ablation ladder (MMLU-Pro x6)" python3 scripts/run_ablation_ladder.py
run "mechanism A5 rung (mt_bench, humaneval)" \
    python3 scripts/run_ablation_ladder.py --only A5_cached --datasets mt_bench,humaneval
run "E6 cache-ratio sweep (4 points)" python3 scripts/run_sensitivity.py --axis cache
run "E6 fixed-K sweep (6 points)" python3 scripts/run_sensitivity.py --axis k

echo "=== [driver] ALL PHASES DONE ($(date +%F\ %T)) ==="
} >> "$LOG" 2>&1
