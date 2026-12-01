# CPU threads / TPOT experiment

Approved matrix: Qwen3-30B-A3B and DeepSeek-V2-Lite × nano / KT / MoE-SpAc × 4, 8, 16, 32, 64 native compute threads. MT-Bench first-turn 80 requests, one run per cell, 512-token budget, native EOS. All inference is serial on GPU1; CPU placement is native and unrestricted by taskset.

Frozen expert capacities: nano Qwen 2016 / DeepSeek 1092; MoE-SpAc Qwen **B24 1106** / DeepSeek **256**; KT routed experts on CPU. MoE-SpAc's Qwen executable and libraries are copied from the B24 capacity-compatible build. No capacity calibration or implicit fallback is allowed.

The current nano working tree (including its uncommitted changes), KT Python implementation and local adapters, and SpAc binaries are copied under `sources/`. Source manifests, full model hashes, topology, and original Git state are in `metadata/`. The benchmark does not modify the framework repositories.

Commands, from this directory:

```bash
python scripts/prepare.py
python scripts/run.py --stage smoke
python scripts/run.py --stage formal
/home/linke/miniconda3/envs/ktransformers/bin/python scripts/report.py
```

`--stage all` performs all smoke tests before starting formal measurements. Optional selectors: `--model qwen|deepseek`, `--system nano|kt|spac`, `--threads 4|8|16|32|64`. Successful cells are skipped. Failed or partial cells require inspection and `--retry-failed`, which archives the entire cell before restarting it with a fresh engine; per-request resume would change runtime state and is prohibited. A runner lock prevents overlapping launches. The runner also checks GPU1 is idle before every cell.

Add `--detach` to keep the experiment running independently of a terminal; the launcher PID and exact command are written to `launcher.json`, with output appended to `main.log`.
`--wait-for-runner` queues behind an existing runner using the experiment lock. `python scripts/status.py` prints progress without loading a model.

Each smoke cell uses requests 81 and 133 with a 64-token budget. The SpAc smoke-only `omp_observer.so` observes the actual GOMP team size without changing affinity. It is absent from formal measurements. The same-build parameter probe and `/proc` snapshots accompany formal measurements. Nano/KT audit named expert threads after load, after warmup and after all requests, including physical-core uniqueness (SMT siblings count as the same core).

Interpretation: N controls native expert/compute teams, not the total number of OS threads. Auxiliary threads are recorded separately. Framework-specific input, precision, sampling, timing and stopping semantics are retained. KT replay timing excludes sampling and capture, while its including-capture metric is also recorded. Each point is a single 80-request pass; request P95 is not a repeated-run confidence interval.

Progress: `status.json`, `progress.json`, and `main.log`. Final artifacts: `REPORT.md`, `summary.csv`, `per_request.csv`, `results.json`, `audit.json`, and the two models' PNG/PDF/SVG curves. Only completed formal cells enter the report. Smoke measurements, rejected attempts, missing decode intervals, and historical results are not silently included in formal means.
