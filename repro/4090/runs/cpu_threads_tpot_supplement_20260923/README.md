# CPU TPOT supplement, 2026-09-23

24 new cells / 1920 formal MT-Bench requests, 48 smoke requests. The original
30 cells under `../cpu_threads_tpot_20260922` remain immutable and are included
by reference in the combined report.

- Native N=24: both models, all three systems, original protocol.
- nano DeepSeek: N=4/8/16/24/32/64, exact historical three-dataset MT-Bench
  configuration, prompts, profiled slots, greedy and fixed output. CPU experts
  use N threads; BLAS/OMP remain 1, process CPU0–63 and memory on NUMA0.
- MoE-SpAc: both models, all six N, external taskset CPU0 through N−1 only.
  No native thread flags or OMP/MKL thread limit. N is the available physical
  core count, not necessarily the number of created threads.

All runs use GPU1 serially. Read `REPORT.md`, `status.json`, `progress.json`,
and `main.log`. Successful cells are resumable, partial cells are never resumed.
Only after inspecting failures, pass `--retry-failed` to archive and restart.

```bash
/home/linke/miniconda3/bin/python scripts/prepare.py
/home/linke/miniconda3/bin/python scripts/run.py --stage all --detach
```

Sources and model weights reuse the original frozen manifests. Preparation
also proves the 167 historical inference/config source hashes match the frozen
nano snapshot. Historical prompts/config/slot profile are copied into metadata.
Local code and inputs are frozen before smoke; formal follows only after all
selected smoke cells pass. Reports regenerate after each complete cell.
