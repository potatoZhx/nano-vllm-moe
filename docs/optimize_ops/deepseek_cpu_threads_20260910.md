# DeepSeek-V2-Lite CPU expert 线程调优（2026-09-10）

在 RTX 4090 + AMD EPYC 9554 上，将 BF16 CPU expert 从 16 调至 32 线程，默认动态 K9 的 8×64-token MMLU workload 经 ABBA 复测，平均 TPOT 从 **21.897 降到 20.341 ms（降低 7.11%）**。`configs/models/deepseek-v2-lite.toml` 的自动配置和 `deepseek_v2_lite_model_free_k9` benchmark preset 均采用 `kt_num_threads=32`。

## 测试条件与结果

基线代码：`8cc20c28711fb9bdbc0d3f5ef0d1cd939c5d6c27`。DeepSeek-V2-Lite BF16，单请求，cache ratio **42/64=0.65625**，动态 K 上限 9、verify graph buckets 2–10，`avx2_bf16`、single-weight、单 CPU worker pool。GPU 0，NUMA 0 分配内存和运行 CPU experts；两种线程数均限定主进程 CPU affinity 0–63。

每次启动独立进程；相同前 8 条 MMLU Pro prompts，实际平均 149.125 prompt tokens，输入上限 447、context 512、输出 64 tokens、ignore EOS、temperature 0。graph buckets 预热后重置 seed 和 profile。保留 engine profile，关闭逐算子 timing 和额外 CUDA 同步。TPOT = decode time / 63，不含 prefill。

| 顺序 | CPU 线程 | TPOT ms | Verify ready ms/轮 | Draft ms/次 | Verify 轮数 | Draft 次数 |
|---|---:|---:|---:|---:|---:|---:|
| A0 | 16 | 22.900215 | 43.8834 | 12.2398 | 139 | 435 |
| B0 | 32 | 20.226107 | 33.9244 | 12.1976 | 148 | 415 |
| B1 | 32 | 20.455926 | 33.8457 | 12.1126 | 150 | 423 |
| A1 | 16 | 20.894175 | 43.3982 | 12.3116 | 119 | 427 |

按调用次数加权，verify 从 43.660 降到 33.885 ms/轮，draft 从 12.275 到 12.155 ms/次。Verify 使用 `spec_verify_accept_ready_ms`，边界是调用 ModelRunner.run_verify 前到主机消费 acceptance 结果；它包含等待，不代表纯 GPU kernel 或 CPU GEMM 时间。Draft 使用 `profile_spec_run_draft_infer_ms_total / profile_spec_run_draft_calls`。

接受率从 87.007% 到 84.726%，动态控制器产生更多、更短的 verify。因此，不能把 verify 每轮约 22.4% 的下降全部解释为相同工作量下的算子提速。下面的固定路由实验提供等工作量证据。

## 默认采样方式补测

取消外层进程 affinity 限制，保留 GPU 0 / NUMA 0 内存分配，使用默认 temperature=0.8。对照显式设置 16 线程，候选不传 `--kt-num-threads`，直接读取更新后的默认 K9 preset。

| 配置 | TPOT ms | Verify ready ms/轮 | Draft ms/次 |
|---|---:|---:|---:|
| 16 线程对照 | 24.793697 | 42.5453 | 12.4193 |
| 32 线程默认 | 22.922629 | 37.2108 | 12.3719 |

TPOT 降低 7.55%，16 条请求全部通过输出校验。metadata 确认 `kt_num_threads=32` 且没有手动线程覆盖，native 日志确认 worker pool `[numa:threads][0:32]`。这是一组补充 A/B，不是另一次 ABBA。

## 固定路由直接证据

重放此前采集的 26 组真实路由，使用固定随机 seed 的合成权重和输入，9-token bucket、top-6、42 GPU slots，两种线程数使用相同 affinity 和 NUMA placement。每种模式 5 次预热、20 次测量，graph 模式打乱测量顺序。

| 每层调用 | 16 线程 ms | 32 线程 ms |
|---|---:|---:|
| CPU 原生任务 | 1.176557 | 0.695456 |
| CPU graph（含提交、同步、拷贝） | 1.214450 | 0.730859 |
| GPU routed graph | 0.486014 | 0.485044 |
| CPU/GPU routed 重叠后执行 shared | 1.290878 | 0.833864 |

CPU 原生调用降低 40.89%，GPU 调用基本相同。每个 CPU graph 输出与本进程原生参考逐位一致；跨 16/32 线程，26 组原生输出 SHA-256 全部一致。该测试证明这一工作负载存在 CPU 线程扩展收益，不测量完整模型权重工作集，也不直接预测端到端 TPOT。

## 回退 shared overlap

先前候选保持原来的宽 shared MLP，在 GPU routed experts 后、CPU finish 前运行 shared。固定输入、KV、cache、权重的完整 verify graph 配对测试，三个快照分别节省 1.229、1.234、1.246 ms，210 次最终 hidden-state 对比均逐位一致。

但默认动态 K 的 8×64-token ABBA 端到端平均 TPOT 为 22.705 → 23.153 ms（慢 1.97%）。它未满足默认推广条件，模型实现、配置开关与关联测试全部回退，patch 和诊断工具保存在实验目录。当前线程调优结果使用原有 shared 调度。

## 适用范围与验证边界

32 线程需要所选 NUMA 节点的进程 affinity 中至少有 32 个可用物理核心，运行时已有容量校验；资源较少时显式覆盖 `kt_num_threads`。本次收益测于 EPYC 9554、短上下文、cache 0.65625；没有重跑旧的 10%–30% cache capacity matrix，也不将该收益推广到其他 CPU 或长上下文。

32 条 ABBA 请求均通过长度和输出结构校验。这不等于回答质量评估。两个线程数的端到端 greedy output digest 每组均为 0/8 相同；16 线程自身复测为 1/8 相同，32 线程自身复测为 0/8 相同。当前动态/cache/prefetch 路径的端到端复现性仍是独立问题；此次只在固定输入 CPU 算子层建立了跨线程数逐位等价证据，没有确定生成差异的根因。

历史 fixed-K4、model-free K6 和 Qwen preset 保留原参数。自动配置与 maintained K9 preset 的现有配置测试增加 32 线程断言，45 项相关测试通过。

## 原始证据与复现

实验目录：`/home/linke/benchmark_outputs/shared_overlap_optimization_20260910/`。

- `run_threads.py` 与 `cpu16_r0/cpu32_r0/cpu32_r1/cpu16_r1`：ABBA；各目录的 `invocation.json` 保存准确命令、环境、源码版本和 diff，`summary.json` 保存每条输出 token IDs、校验与 profile 路径。
- `bench_threads.py`、`threads16_checked.json`、`threads32_checked.json`：固定路由与跨线程输出 hash。
- `summarize_threads.py`、`aggregate.json`：按调用次数汇总 verify/draft。
- `run_defaults.py`、`sampling_cpu16`、`sampling_default`：默认采样与无外层 affinity 限制的补测。
- `paired_graph_results.json`、`paired_graphs.py`、`shared_overlap_reverted.patch`：shared 固定输入诊断和已回退候选。
- `REPORT.md`：本次实验完整记录；此前 CPU 关键路径因果实验见相邻 `verify_critical_path_20260910/REPORT.md`。

在实验目录内重跑 CPU ABBA 的单项（使用新的输出目录名）：

```bash
/home/linke/miniconda3/envs/nano_moe_refactor/bin/python run_threads.py reproduce_cpu32 --auto --extra --kt-num-threads 32
```

固定路由 microbenchmark：

```bash
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /home/linke/miniconda3/envs/nano_moe_refactor/bin/python bench_threads.py --tag reproduce_threads32 --threads 32
```
