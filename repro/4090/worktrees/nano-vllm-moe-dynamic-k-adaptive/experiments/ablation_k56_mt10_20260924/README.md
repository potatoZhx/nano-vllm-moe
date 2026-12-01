# K=5 / K=6：DeepSeek 与 Qwen 八档累加消融冒烟

两模型各两套：deepseek_k5、deepseek_k6、qwen_k5、qwen_k6。
每套 8 档 × 10 MT-Bench 请求，共 32 档、320 条计时请求。
四套串行使用 GPU1 / CPU0–63 / NUMA0 / KT16；不修改旧脚本、默认模型配置或旧结果。

| 档位 | 功能 | 本轮 K |
| --- | --- | --- |
| A0 | Offload eager，零 routed cache | 不使用 draft |
| A1 | + 每层均匀静态 cache | 不使用 draft |
| A2 | + 严格 cache-only draft，eager | 本套固定 5 或 6 |
| A3 | + CUDA Graph | 同上 |
| A4 | + 模型原生 rerouting | 同上 |
| A5 | + updater | 同上 |
| A6 | + profile 分层 slots | 同上 |
| A7 | + Dynamic K | DeepSeek 3–6 / Qwen 1–9，不改上限 |

A0/A1/A7 虽在两套之间计算配置相同，仍独立重跑，不复用计时结果。
A0/A1 的 inactive max_draft_tokens 字段保持原值 4；A2–A6 唯一配置变化为 max_draft_tokens。
逐轮检查 K，末尾输出不足时允许较小 K；数值检查由原来的 1/5 token 改为 1/(K+1) token，
覆盖实际 6/7-token verify。现有 Graph 桶、KT capture 和 eager 适配范围已经覆盖，无需扩展。

沿用各模型上一轮全部其他口径：10条固定 MT40 子集、512 输出、greedy、ignore_eos、
seed42+原索引、32-token 预热、context4096、KV25×256、BS1。
加载、校准、Graph capture、预热、prefill 不计入 TPOT；每请求 decode 分母为 511。
DeepSeek 的 dense 第0层/shared experts 始终驻留 GPU；cache 总预算 1092 slots，rerouting 为 round_robin。
Qwen 总预算 2016 slots，rerouting 为 entropy_cache_bias；A6/A7 复用既有 held-out profile。
所有当前模型优化与此前 eager 开销修复保持一致，不新增其他实验轴。

复用上一轮串行 worker、资源检查、静态缓存/权重/路径审计；新代码仅参数化 K 与协调四套。
冻结源代码、配置、输入和模型文件元信息。30 分钟低频监控；任何异常停止队列并保留现场。
每套自动输出 summary.csv、report.md、outputs.json 和一张八档累加图（png/pdf/svg）；
全部完成后根目录输出四列 TPOT 对照表及 32 档完整 CSV。

上一轮 DeepSeek 包括 A0 在内有重复输出告警，本轮保持同一生成口径，不隐式截断或过滤。
不要求逐 token 一致；每档10条单次仅为冒烟，不等于质量无损或统计显著性证据。

```bash
/home/linke/miniconda3/envs/nano_moe_refactor/bin/python experiments/ablation_k56_mt10_20260924/batch.py --output results/ablation_k56_mt10_20260924 --prepare-only
/home/linke/miniconda3/envs/nano_moe_refactor/bin/python experiments/ablation_k56_mt10_20260924/batch.py --output results/ablation_k56_mt10_20260924 --detach
```
