# DeepSeek-V2-Lite 八档累加消融冒烟

沿用 Qwen 修复后的八档设计，每档 MT-Bench 10 条、单次运行，只生成一张累加图。
此目录独立保存 DeepSeek 适配，不修改已完成的 Qwen 实验或模型默认配置。

| 档位 | 新增能力 | routed GPU cache | K |
| --- | --- | --- | --- |
| A0 | Offload eager | 0 | — |
| A1 | 静态均匀 cache | 26 × 42 | — |
| A2 | 严格 cache-only draft，eager | 同上 | 4 |
| A3 | draft / verify CUDA Graph | 同上 | 4 |
| A4 | DeepSeek 原生 round-robin rerouting | 同上 | 4 |
| A5 | 当前完整 updater | 同上 | 4 |
| A6 | profile 分层 slots | 总量仍为 1092 | 4 |
| A7 | 当前原生 Dynamic K | 同上 | 3–6 |

末尾剩余 token 不足时 K 可以低于表中下限。A2/A3 使用 drop_miss；
A4 之后使用 auto 模型配置原生 round_robin，不混入 Qwen entropy_cache_bias。
近期三数据集 drop_miss 结果是去掉 rerouting 的配置，不视为本轮完整系统的同配置对照。

物理第 0 层是 dense 层；26 个 MoE 层为物理层 1–26。
dense、attention、router、shared experts 等非 routed 参数始终驻留 GPU，
A0 仅将 routed experts 全部交给 CPU；代码检查 shared experts GPU 参数字节数非零且各组相等。
A1–A5 每层 42 slots；A6/A7 复用 v2 消融已校准的 held-out ShareGPT profile，
不增加新校准请求，不使用这 10 条测试请求训练 profile。

A0/A1 decode、A2 verify 使用 graph-compatible KT hybrid 算子的 eager 执行，
不 capture/replay；draft 保持原 cache-only 路径。适配从首个 MoE 层而非 dense 第 0 层
读取 execution_mode。计时前检查 generic eager 与 hybrid 算子数值接近，含 shared experts。
DeepSeek MLA、6-route layout、route GEMM 优化按当前默认在所有档位保持一致；
初始化后移除默认设备拦截、禁用 inactive profiling 热路径开销的修复同样应用于所有档位。

固定资源：GPU1 / CPU0–63 / NUMA0 / KT16 / BS1 / context4096 / KV25×256。
固定数据：MT40 的索引 0,4,8,12,16,20,24,28,32,36；模型原生 BOS；
greedy、seed=42+原索引、512 输出、ignore_eos；每组 32-token 独立预热。
TPOT=1000×总 decode 秒数 / 总 511 个间隔；排除加载、校准、Graph capture、预热和 prefill。
各组独立进程；组内缓存连续。在线组校准和预热可能改变缓存，实际 placements 留档。

复用已验证的串行 supervisor，配置、代码、输入冻结后依次运行。
每 30 分钟写入监控；检查进程退出、输出长度、静态 cache 未变、Graph 路径、
updater submit、权重抽样和 Dynamic K 范围。失败保留现场并停止，不静默跳过或覆盖。
全部通过后自动生成 summary.csv / report.md / ablation.png/pdf/svg / outputs.json。
不要求跨档逐 token 相同；轻量重复/乱码检查不等于正式质量评估。

```bash
/home/linke/miniconda3/envs/nano_moe_refactor/bin/python experiments/ablation_deepseek_mt10_20260924/run.py --output results/ablation_deepseek_mt10_20260924 --prepare-only
/home/linke/miniconda3/envs/nano_moe_refactor/bin/python experiments/ablation_deepseek_mt10_20260924/run.py --output results/ablation_deepseek_mt10_20260924 --detach
```
