# Cache update 配置的三数据集 TPOT 命令

入口要求显式提供实验 profile，避免把历史基线与新算法配置混淆。在当前 worktree 根目录：

```bash
bash scripts/bench_qwen_cache_update_20260912.sh qwen_cache_update_packed_slab_lazy
```

也可顺序运行单个数据集：

```bash
bash scripts/bench_qwen_cache_update_20260912.sh qwen_cache_update_packed_slab_lazy mmlu_pro
bash scripts/bench_qwen_cache_update_20260912.sh qwen_cache_update_packed_slab_lazy mt_bench
bash scripts/bench_qwen_cache_update_20260912.sh qwen_cache_update_packed_slab_lazy humaneval
```

这里的 `packed_slab_lazy` 是已完成 8 prompt 筛选的候选，尚待独立样本确认；最终选择
及完整消融以 [结果报告](../cache_update/idle_recovery_20260912.md) 为准。原始 cyclic
控制使用 `qwen_cache_update`；仅 packed + slab 使用 `qwen_cache_update_packed_slab`。
各配置均保留 causal reroute confidence C。历史 `bench_qwen_best_20260911.sh` 继续
对应旧配置，文件不作替换。

默认 Qwen3-30B-A3B、GPU2、CPU64–96、KT16、ratio 0.3125、Dynamic K 1–9；
三个数据集分别为 MMLU-Pro validation 70 条、MT-Bench 80 条、HumanEval 164 条。
每请求强制生成 512 tokens，temperature 0.8、seed 20260719，逐请求重置随机种子；
真实 warmup verify buckets 2–10。六项 controller 参数与正式 ABBA 相同。
该入口测量 TPOT，不计算答案准确率或 HumanEval pass@k。

实际运行使用 `experiments/cache_update_optimization_20260911/benchmark_entry.py`，
显式固定 KV cap 25，记录实际配置、warmup prior 和阶段内存数据，不启用权重探针。
若资源不足以提供 25 blocks 则报错。输出位于
`results/qwen_cache_update_20260912_<UTC>/<profile>/<dataset>/`。不要复用旧输出目录。
逐数据集失败会继续剩余数据集，脚本最终返回非零码。

```bash
# 不创建模型，仅验证数据集及配置 case；dry run 不测量或验证实际 KV 容量。
bash scripts/bench_qwen_cache_update_20260912.sh --dry-run qwen_cache_update_packed_slab_lazy

# 重放筛选工作量；与 512-token 全量结果不能直接比较。
QWEN_BENCH_NUM_SAMPLES=8 QWEN_BENCH_SAMPLE_OFFSET=16 \
QWEN_BENCH_OUTPUT_TOKENS=128 \
bash scripts/bench_qwen_cache_update_20260912.sh qwen_cache_update_packed_slab_lazy mmlu_pro
```

可通过 `CUDA_VISIBLE_DEVICES`、`QWEN_BENCH_CPU_LIST`、`QWEN_BENCH_PYTHON`、
`QWEN_BENCH_OUTPUT` 调整资源和输出位置；`QWEN_BENCH_KV_BLOCK_CAP` 默认 25。
资源或 KV 改变后需要同条件重测对照。默认 Python 为
`/home/linke/miniconda3/envs/nano_moe_refactor/bin/python`，MMLU 输入为旧 unified
worktree 中已缓存的 validation JSONL，另两个数据集沿用 `/data1/datasets` 下的入口。
`QWEN_BENCH_MMLU_PATH` 可指定另一 JSONL；改变输入后须记录实际样本范围。

单次三数据集运行不自动构成公平 ABBA；本次性能结论使用
`run_comparison.py` 的资源、源码、配置检查和新鲜对照。共享主机有其他任务时，
继续在同一设备和 CPU 设置上配对重跑，并保留漂移超限或无效的原始结果。
