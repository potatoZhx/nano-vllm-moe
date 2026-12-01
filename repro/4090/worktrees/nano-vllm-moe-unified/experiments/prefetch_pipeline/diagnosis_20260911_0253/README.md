# 固定 K=4：Prefetch OFF / ON 性能诊断

固定 K=4 后，这个负载上 Prefetch ON 有明确收益。三次请求的平均 TPOT 从
49.620 ms/token 降至 32.993 ms/token，下降 33.51%；第一次请求下降 20.78%。
完整 K=4 verify 轮次的 CPU token-expert 路由工作量，在独立诊断请求中下降 83.61%。
这些数字不表示 CPU 专家计算时间已被直接测量。

## 相同负载的延迟对照

两侧都采用 Qwen3-30B-A3B、GPU #0、seed=42、同一 38-token prompt、
temperature=0、ignore_eos=True、64 个输出 token。固定 `max_draft_tokens=4`，
`draft_stop_policy=none`，关闭 acceptance predictor；配置校验所需的 route-cost
mode / stop rule 分别为 `shadow` / `first_increase`。
保留其余 Qwen auto 模型参数，包括 40 slots、predictive、CUDA Graph、0.99 显存预算。
两侧均使用单请求调度和与成功 benchmark 一致的 CPU 执行标志。

两个独立进程依次运行 OFF、ON。每个进程连续运行三次同一请求，保留自然演进的
专家缓存；第 1 次没有前序真实请求，第 2/3 次复用前次缓存状态。
未安装旧 pipeline collector，未增加 CUDA Event 或每轮同步，未开启
engine/spec profiler。采用仓库 `run_prompt_generate` 的 step 墙钟口径，
排除 prefill；TPOT 分母为 `64-1=63` 个输出 token 间隔。

| 请求 | OFF TPOT（ms/token） | ON TPOT（ms/token） | TPOT 降幅 | OFF / ON verify 轮数 |
|---|---:|---:|---:|---:|
| 1 | 51.142 | 40.516 | 20.78% | 21 / 17 |
| 2 | 49.490 | 32.464 | 34.40% | 21 / 16 |
| 3 | 48.230 | 26.000 | 46.09% | 21 / 14 |
| 三次平均 | 49.620 | 32.993 | 33.51% | — |

后两次属于保留缓存的重复请求，三次不是独立冷启动样本。结果限于这个短请求负载，
不能推广为所有 prompt 的通用加速比。

## 收益来自哪里

引擎已有的轻量 spec 计数器给出的阶段调用时长如下，均来自前三次延迟请求。
这是执行调用的墙钟包络，包括必要的等待，不是 GPU 或 CPU 的纯计算时间。

| 指标 | OFF | ON |
|---|---:|---:|
| 平均每次 verify 调用（ms） | 96.052 | 62.071 |
| 每请求累计 verify 时间平均值（ms） | 2017.100 | 972.453 |
| 平均每次 draft 调用（ms） | 13.931 | 18.187 |
| 每请求累计 draft 时间平均值（ms） | 1100.570 | 1091.201 |
| 每请求保留的 accepted draft tokens | 42 / 42 / 42 | 46 / 47 / 49 |

verify 调用变快，完成 64-token 请求所需的 verify 轮数也更少。固定 K 没有固定
draft 的接受率：预取改变缓存内容，缓存内可用专家更贴近路由时，可以改善 reroute
后的 draft。这与本次保留 accepted tokens 增多、每轮输出增多的观测一致。
另一方面，ON 的单次 draft 调用更长，说明预取工作存在成本；本次 verify 与轮数收益
超过了这些成本。这里没有把 draft 增量全部归因到某一个线程或算子。

## CPU 专家路由诊断

前三次延迟测量后，另跑第 4 次诊断请求，在每次 verify 后一次性读回 48 层已有的
`_graph_kt_cpu_route_count` / `_graph_kt_active_route_count`。这些计数在 verify CUDA Graph
构造 CPU 路由 mask 时更新，两侧用相同方法读取，不依赖 Prefetch ON 才有的 metadata。
一次 route 表示一个 token 分配给一个专家的工作项，不是唯一专家个数或 CPU 毫秒。

读回引入同步，因此第 4 次请求的延迟没有混入上表。输出末尾不足 4 个 draft token
时，引擎按剩余输出预算截断；下表只比较完整 K=4、verify bucket=5 的轮次。
每个完整轮次都有 `48 层 × 5 tokens × top-8 = 1920` 个路由工作项。

| 完整 K=4 轮次指标 | OFF | ON |
|---|---:|---:|
| 诊断轮次数量 | 19 | 15 |
| 每轮 CPU routes 平均值 | 1270.053 | 208.200 |
| CPU route 比例 | 66.15% | 10.84% |
| 每 verified token 的 CPU routes | 254.011 | 41.640 |

CPU routes 每轮减少 83.61%，支持“预取减少 verify CPU 专家工作量”这一机制。
还匹配到一对完整的相同 token 上下文和相同 verify bucket：上下文长度为 43，
CPU routes 从 1139 降至 256，减少 77.52%。这是单个匹配样本，未冒充多请求统计。

两侧三次最终输出序列不完全相同，共同输出前缀分别为 61、27、48 tokens。
因此固定 K 对照控制了配置和请求负载，没有冻结整个请求的路由轨迹或 token 序列。
不要把平均 CPU routes 降幅解释成严格同路由的 CPU 时间降幅。

默认关闭了 consumption diagnostics；结果里的 `prefetch_consumed_count=0`
不能解读为预取没有被使用。CPU 路由下降采用上述独立 CUDA Graph 计数验证。

## 为什么此前图上 ON 更慢

旧图只选择了动态 K 配置下的第 3 轮，两侧实际只有 1 次 draft；77.15 / 82.45 ms
不代表整次请求。旧 trace 的完整 decode 包络其实为 OFF 3204.875 ms、ON 2678.686 ms，
ON 已缩短约 16.42%，verify 轮数为 33 / 24。
旧 collector 的 CPU 轨道记录了预取主机调用和等待，不满足 CPU 专家计算时间的要求，
不应再用它推断 CPU 计算是否被优化。本次没有重用那条 CPU 时间线。
CPU 专家计算时间的正确时间线仍需采集原生专家执行区间，本报告只完成固定 K 的性能与路由诊断。

## 数据、复现和回退

- [comparison.json](results_k4_checked/comparison.json)：汇总与配置一致性校验。
- [latency.csv](results_k4_checked/latency.csv)：逐次延迟结果。
- [off.json](results_k4_checked/off.json) / [on.json](results_k4_checked/on.json)：完整配置、输出 tokens、阶段计数与逐层 CPU 路由。
- [run.py](run.py)：测量入口；[analyze.py](analyze.py)：分析及数据校验。
- [provenance.json](provenance.json)：基线提交、文件哈希、运行状态与保留的早期尝试。

```bash
cd /home/linke/nano-vllm-moe-unified
bash experiments/prefetch_pipeline/diagnosis_20260911_0253/reproduce.sh
```

默认使用前次实验建立的独立 `.venv`，新结果写入带时间戳的目录。可设置 `GPU`、
`PYTHON`、`OUTPUT_DIR`；输出目录必须不存在。
仓库引擎、模型配置和旧实验结果均未修改；删除本诊断目录即可回退本次新增内容。
`results/` 是按新要求中止的动态 K 尝试；`results_k4/` 是诊断断言尚未处理输出尾轮时的
未完成尝试，均未纳入最终对照。最终采用 `results_k4_checked/`。
