# DeepSeek-V2-Lite cumulative ablation (2026-09-20)

Six independent, serial runs, using the latest auto profile at commit 45bf1da.
Each uses MT-Bench's first 40 first-turn prompts, greedy decoding, 512 output
tokens, ignore EOS, batch 1, seed 42+i. All three DeepSeek kernel optimizations
(fused QKV, route plan and route GEMM) stay enabled throughout: this ladder
isolates system mechanisms, not those individual kernel optimizations.

| Stage | Graphs | Draft policy | Updater | K |
| --- | --- | --- | --- | --- |
| A0 Offload | eager | none | off | none |
| A1 + CUDA Graph | standard heterogeneous graph | none | off | none |
| A2 + Cache-only draft | draft + verify | drop_miss | off | fixed 4 |
| A3 + Rerouting | draft + verify | round_robin | off | fixed 4 |
| A4 + Updater | draft + verify | round_robin | latest direct-active all | fixed 4 |
| A5 + Dynamic K | draft + verify | round_robin | latest direct-active all | adaptive 3–6 |

GPU 1 (4090), NUMA 0 memory, CPU affinity 0–63, KT 16 threads, 26×42=1,092
resident expert slots, common KV cap of 25×256 tokens, context limit 4096.
Startup, calibration, graph capture, separate 32-token warmup and prefill are
excluded from TPOT. Fixed K4 is a chosen control, not a best-K sweep.

DeepSeek prompts use `encode_prompt_for_model`, explicitly preserving BOS.
The text formatter remains unchanged. The 2026-09-19 aligned runner tokenized
with an external tokenizer without this explicit BOS restoration; historical
14.092 ms is therefore context, not a same-input control for this experiment.

Quality is assessed separately; identical greedy token sequences are not a
pass criterion. Outputs, actual K, acceptance counts, traces, effective config,
warmup graph-dispatch evidence and resident weight checks are all retained.
Source/config/data/tokenizer hashes are checked before and after each worker.
Existing Qwen measurements and production configuration are not modified.

```bash
/home/linke/miniconda3/envs/nano_moe_refactor/bin/python \
  experiments/ablation_deepseek_mt40_20260920/run.py \
  --output results/deepseek_ablation_mt40_20260920 --prepare-only

/home/linke/miniconda3/envs/nano_moe_refactor/bin/python \
  experiments/ablation_deepseek_mt40_20260920/run.py \
  --output results/deepseek_ablation_mt40_20260920 --detach
```

The detached supervisor checks resources before each stage, monitors an active
worker every 30 minutes, and notices exit immediately. It never kills other
users' jobs. A worker with no progress for over 30 minutes fails explicitly.
Completed stages are retained; failures are not silently retried or overwritten.
Partial summary.csv is refreshed after each completed stage. After all six,
CPU-only report.py runs in the existing ktransformers environment (matplotlib
checked before model execution) and creates report.md and PNG/PDF/SVG figures.

## Completed results (reviewed 2026-09-21)

All six stages completed on 2026-09-20 at 14:40 UTC (240/240 requests).
TPOTs in ladder order: 62.967, 20.265, 18.542, 19.166, 14.125, 14.198 ms.
Graph and updater improved performance substantially. Round-robin rerouting
increased TPOT by 3.37%; Dynamic K increased it by 0.52% in this single run.
Do not report every stage as an improvement, or infer repeat-run significance.

See [the reviewed interpretation](interpretation.md),
[full report](../../results/deepseek_ablation_mt40_20260920/report.md),
[CSV](../../results/deepseek_ablation_mt40_20260920/summary.csv), and
[figure](../../results/deepseek_ablation_mt40_20260920/ablation.png).
Saved measurement hashes and recomputed TPOTs were verified. Text spot checks
also found repeated continuations and incorrect initial answers in both the
offload and speculative stages; execution integrity is not a quality pass.
