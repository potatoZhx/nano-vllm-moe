# 默认 cache update 配置的三数据集 TPOT 命令

在 `/home/linke/nano-vllm-moe-cache-update` 根目录运行：

```bash
bash scripts/bench_qwen_cache_update_20260912.sh
```

默认 profile 为 `qwen_cache_update_packed_slab_snapshots_incremental`：packed H2D、
slab7、lazy canonical rank、early publication、版本化候选视图、未变对象复用和增量顺序。
保留 causal reroute confidence C、普通 LRU、原预算和安全的权重/LUT 发布协议。
该方案按用户“性能相近时优先清晰设计”的偏好选定；完整证据与限制见
[结果报告](../cache_update/cache_update_results_20260912.md)。
9月13日原窗口直接复测为历史版24.743、当前方案25.291 ms，未验证超过原最优的
TPOT收益；此处是实验入口默认，不是已验证的新最优。原协议对照命令见
[基线复核](../cache_update/historical_baseline_recheck_20260913.md)。

脚本默认依次运行 MMLU-Pro、MT-Bench、HumanEval。也可以显式指定配置和数据集：

```bash
bash scripts/bench_qwen_cache_update_20260912.sh qwen_cache_update_packed_slab_snapshots_incremental mmlu_pro
bash scripts/bench_qwen_cache_update_20260912.sh qwen_cache_update_packed_slab_snapshots_incremental mt_bench
bash scripts/bench_qwen_cache_update_20260912.sh qwen_cache_update_packed_slab_snapshots_incremental humaneval
```

默认 Qwen3-30B-A3B、GPU2、CPU64–96、KT16、ratio0.3125、Dynamic K1–9。
数据集分别为 MMLU-Pro validation70条、MT-Bench80条、HumanEval164条。
每请求强制生成512 tokens，temperature0.8，seed20260719+源索引，逐请求重置随机种子；
真实 warmup verify buckets2–10，六项 controller 参数与正式 ABBA 相同。
该入口测TPOT，不计算答案准确率或HumanEval pass@k。当前性能验证覆盖两组32×128和
一组8×128的MMLU窗口，全量三数据集命令只作过dry run，不宣称已获得三个数据集的收益。

实际运行使用 `experiments/cache_update_optimization_20260911/benchmark_entry.py`，
固定KV cap25，记录实际配置、warmup prior和阶段内存，不启用权重探针。
若资源不足以提供25 blocks则报错。输出位于
`results/qwen_cache_update_20260912_<UTC>/<profile>/<dataset>/`；不要复用旧输出目录。
逐数据集失败会继续剩余数据集，脚本最终返回非零码。

```bash
# 仅验证配置和数据集case，不创建模型，不验证实际KV可用容量。
bash scripts/bench_qwen_cache_update_20260912.sh --dry-run

# 重放本轮默认配置的短工作量；与512-token全量结果不能直接比较。
QWEN_BENCH_NUM_SAMPLES=8 QWEN_BENCH_SAMPLE_OFFSET=24 \
QWEN_BENCH_OUTPUT_TOKENS=128 \
bash scripts/bench_qwen_cache_update_20260912.sh qwen_cache_update_packed_slab_snapshots_incremental mmlu_pro
```

原安全cyclic控制使用 `qwen_cache_update`；有32请求收益证据的独立传输等待方案使用
`qwen_cache_update_packed_slab_lazy_target_wait`。例如：

```bash
bash scripts/bench_qwen_cache_update_20260912.sh qwen_cache_update
bash scripts/bench_qwen_cache_update_20260912.sh qwen_cache_update_packed_slab_lazy_target_wait
```

可通过 `CUDA_VISIBLE_DEVICES`、`QWEN_BENCH_CPU_LIST`、`QWEN_BENCH_PYTHON`、
`QWEN_BENCH_OUTPUT` 调整资源和输出；`QWEN_BENCH_KV_BLOCK_CAP` 默认25。
资源或KV改变后需要同条件重测对照。默认Python为
`/home/linke/miniconda3/envs/nano_moe_refactor/bin/python`；MMLU输入为旧unified worktree
中缓存的validation JSONL，另两个数据集使用`/data1/datasets`入口。
`QWEN_BENCH_MMLU_PATH` 可指定另一JSONL；改变输入后应记录实际样本范围。

单次三数据集运行不自动构成公平ABBA。复现短比较可使用：

```bash
/home/linke/miniconda3/envs/nano_moe_refactor/bin/python \
  experiments/cache_update_optimization_20260911/run_comparison.py \
  --gpu 2 --cpu-list 64-96 --kv-block-cap 25 \
  --control qwen_cache_update \
  --profiles qwen_cache_update_packed_slab_snapshots_incremental \
  --repeats 2 --num-samples 8 --sample-offset 24 \
  --output "experiments/cache_update_optimization_20260911/replay_$(date -u +%Y%m%d_%H%M%S)"
```

上述harness记录资源、源码和实际配置，使用新鲜控制。共享主机有其他任务时，仍在
同设备/CPU设置上配对重跑，保留并排除漂移超限或无效结果。历史
`bench_qwen_best_20260911.sh` 继续对应旧配置。
