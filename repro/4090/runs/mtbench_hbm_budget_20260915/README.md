# MT-Bench GPU memory budget sweep

- Budgets: 12, 15, 18, 21 **GiB** on GPU 1 (RTX 4090).
- CACHED and MoE-SpAc: 80 original first-turn MT-Bench prompts per budget.
- KTransformers: unchanged native CPU-experts placement, measured once (80 prompts).
- 720 formal request results in total, one run per request/configuration.
- Raw `User: ...\nAssistant:` prompts exactly preserve the old three-dataset benchmark input format. Greedy, seed 20260719, native EOS, output budget 512, context 1024, CPU affinity 32–63 and 16 expert threads.
- Primary TPOT: arithmetic mean of the per-request native TPOT values. No token-length weighting and no repeated-run error bars.

## Memory calibration

CACHED uses frozen latest auto algorithm defaults, direct-active=all and zero per-layer staging slots. Its existing `gpu_memory_utilization` setting is calibrated so the native allocator produces a bounded 4–8 256-token KV blocks (four are required by the fixed 1024-token context); actual block counts are recorded. The largest fitting profile-weighted expert allocation is calculated from measured non-cache overhead, with a 128 MiB guard. Independent launches showed allocator overhead varying enough to shift the result by several KV blocks, so exact four-block equality is not claimed without engine changes. Actual per-layer cache capacities are checked against the computed allocation in the formal worker.

MoE-SpAc capacity is read from the Qwen3 GGUF prefetch tensor dimension in an isolated source copy. The compile-time capacity validation bound is increased to the full expert count. Only these capacity parameters are changed; decoding, EOS and budget-tail logic are unchanged. Separate packed GGUF files change prefetch tensor capacities; every non-cache tensor is compared in full after writing. Original repositories, binaries and models remain intact.

MoE-SpAc cache slots are selected using measured non-cache overhead to target the paired CACHED sampled peak minus 64 MiB. Each pair must remain below the nominal memory budget. The actual expert slots, ratio (slots / 6144), expert cache bytes and sampled GPU peak are saved independently of the requested budget.

GPU memory is sampled every 0.5 seconds through NVML on the isolated device, including loading and warmup. Sampling cannot prove the absence of shorter spikes. CACHED and KT reuse their native engines across prompts; MoE-SpAc retains its per-request executable lifecycle. Original target precision differences and native timing/EOS semantics are explicitly retained.

## Files and execution

- `metadata/prepared.json`: frozen experiment contract.
- `metadata/spac_capacity_only.patch`: exactly the capacity changes made to the independent build.
- `calibration/`: every memory calibration attempt, memory trace and next-candidate calculation.
- `metadata/final_budget_config.json`: final frozen capacities and actual ratios after calibration.
- `main/<system>/B<budget>/`: native request outputs, TPOT and memory traces.
- `summary.csv`, `per_request.csv`, `REPORT.md`: report generated from formal records only.
- `status.json`: live state; `needs_inspection` means a worker or budget check failed and the driver stopped.

After the initial tokenizer verification and CACHED-only calibration finish:

```bash
python3 /home/linke/mtbench_hbm_budget_20260915/scripts/run.py --phase all > /home/linke/mtbench_hbm_budget_20260915/main.log 2>&1
```

The runner skips completed groups. A partially completed formal group requires inspection before resuming; do not rerun it silently. Calibration requests are separate from formal results.
