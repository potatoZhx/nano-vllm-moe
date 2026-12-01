# DeepSeek A5 without rerouting

Re-run only CACHED using the frozen DeepSeek v2 A5 configuration, overriding
`draft_reroute_policy=drop_miss`. Strict drop-miss now leaves all-miss rows at
zero routed contribution; placeholder expert IDs carry zero weights. Other
rerouting policies retain their original fallback. Shared experts and full
verification are unchanged. This is **not** the historical 14.048 ms A5.

The suite contains 42 groups / 1,930 formal requests, one repetition:

- Three datasets: MMLU-Pro validation 70, MT-Bench 80, HumanEval 164; 512 outputs.
- HBM: 12/15/18/21/24 GiB, MT80, 512 outputs, Dynamic K=3–6.
- Length: original four LongBench-Write prompts, 1024/2048/4096/8192 outputs.
- Fixed K: the five HBM budgets × K=1/2/3/4/6/8, MT40, 512 outputs.

GPU1, CPU0–63, NUMA0, KT16; BLAS/OpenMP1, no affinity interposer; three DeepSeek
kernel flags enabled. Greedy, seed42+source_index, native BOS, ignore_eos=True.
One process per group; request order and cache carry-over match the ablation.
Startup cost calibration plus the same 32-token warmup are excluded from TPOT.

HBM and fixed K share profiled per-layer capacities. NVML load-through-inference
peak must remain below min(budget, physical memory) minus 256 MiB; allocator
peaks are also recorded. Dynamic MT40 reference is the exact first-40 prefix of
the matched HBM run. Length uses 8704 context / 34 KV blocks at a common capacity;
other groups use 4096 / 25. The three-dataset baseline must retain 1092 slots.

## Commands

Use the nano_moe_refactor Python environment:

```bash
python experiments/deepseek_a5_rebench/run.py --output results/deepseek_no_reroute_rebench_20260921 --phase prepare
python experiments/deepseek_a5_rebench/run.py --output results/deepseek_no_reroute_rebench_20260921 --phase run
```

Preparation freezes code/input hashes, hashes the complete checkpoint, and
validates all configurations. Run performs GPU smoke, the full sweep, reports
and final audits. Successful groups are resumable; interrupted groups are
archived and restarted in full. Memory failures reduce shared capacity and
invalidate all affected comparisons. Other errors stop with needs_inspection.
No foreign process is killed when GPU1 is occupied.

For the reviewed capacity-file discovery repair, record a separate resume freeze
before restarting:

```bash
python experiments/deepseek_a5_rebench/run.py --output results/deepseek_no_reroute_rebench_20260921 --phase prepare-resume
python experiments/deepseek_a5_rebench/run.py --output results/deepseek_no_reroute_rebench_20260921 --phase run
```

`plan.json` remains immutable. `plan.resume.json` updates only the four experiment
orchestration files' hashes; all protocol fields, inputs and inference-source
hashes must be identical. Recovery evidence includes before/after source,
the exact diff, the previous status and hashes of all completed raw artifacts.
The final audit checks those artifacts were retained byte-for-byte. Capacity
discovery accepts only `B<budget>_r<revision>.json`, never observation lists.

The supervisor persists status after each group and the worker after each
request; monitor.jsonl records health roughly every 30 minutes. accepted.json
is the only authoritative index of formal successful groups; rejected and
calibration records never enter plotted means. Final audit checks all traces,
output lengths, configuration, shared capacities, weights and checkpoint hashes.

Main TPOT is pooled decode/(N−1). P50/P90 are request variation, not repetition
uncertainty. Outputs, first EOS/post-EOS length and repetition alerts are kept;
no quality score or cross-system speedup claim is made.
