# Qwen MT10: one figure, eight cumulative rungs

Offload eager (zero cache) → static uniform cache → eager cache-only draft →
CUDA Graph → rerouting → updater → profiled slots → Dynamic K.

Exactly eight configurations, ten measured requests each, one repetition. No
removal matrix, Graph × updater matrix, or DeepSeek run. All cache-enabled
configurations retain 2016 active slots. Only A6 introduces per-layer capacities.
Fixed K=4 through A6; A7 uses the current Qwen K=1–9 controller.

MT-Bench source indices 0,4,8,12,16,20,24,28,32,36 from the old first-40 pool.
Greedy, seed42+source_index, 512 outputs ignoring EOS; GPU1, CPU0–63, NUMA0,
KT16, common 4096 context and 25 KV blocks. Independent process per rung,
serial execution, 30-minute persisted monitoring, stop on failure. Startup,
calibration, fixed-input correctness checks and 32-token warmup are not timed.

`runtime.py` reuses the graph-compatible target operators in eager A0/A1 decode
and A2 verify, without capturing or replaying graphs. Drafting retains the
production cache-only path. All rungs disable the unconditional expert-set
`torch.unique` diagnostic while profiling is off; the opt-in attribute does not
change deployment defaults. This does not implement an eager online updater.

```bash
/home/linke/miniconda3/envs/nano_moe_refactor/bin/python experiments/ablation_qwen_mt10_20260924/run.py \
  --output results/ablation_qwen_mt10_20260924_r2 --prepare-only
/home/linke/miniconda3/envs/nano_moe_refactor/bin/python experiments/ablation_qwen_mt10_20260924/run.py \
  --output results/ablation_qwen_mt10_20260924_r2 --detach
```

Preparation freezes configs, source/input hashes, checkpoint file metadata and a
source archive. Old results are untouched. An incomplete worker directory is
never overwritten or silently skipped. A repair requires preserved failure
evidence and a fresh freeze/output root; do not mix inference versions.

Report: one cumulative PNG/PDF/SVG figure, CSV, Markdown, output texts, light
quality flags and raw-file integrity audit. Token identity is not a requirement.
Ten-request smoke results cannot establish statistical significance or quality.

The original output root without `_r1` preserves a failed pre-timing check in
A1 (missing inference-mode scope). The repaired check is regression-tested;
`_r1` reruns all eight configurations without importing earlier timing rows.

The completed `_r1` exposed excessive eager overhead. `_r2` applies the same
hot-path repairs to every rung: restore the implicit CPU default after model
initialization, bypass inactive operation-timing hooks, fuse small Qwen verify
route planning, and use the existing small-route layout for Qwen's eight draft
routes. No GEMM arithmetic, CPU backend, cache budget, or graph switch changes.
These are ordinary GPU kernels in A1/A2, not hidden graph capture/replay.
Diagnostic probes are kept separately in `results/qwen_eager_diagnostics_20260924`.
