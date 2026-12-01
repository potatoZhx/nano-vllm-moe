# Slots-first K6：MT10 冒烟 → MT80 正式消融

顺序固定为 A0 Offload eager → A1 均匀静态缓存 → A2 cache-only draft eager →
A3 CUDA Graph → A4 rerouting → A5 静态分层 slots → A6 updater → A7 Dynamic K。
旧脚本和结果不覆盖；不复用旧计时结果。

- A2–A6 固定 K=6；A7 为 DeepSeek 3–6 / Qwen 1–9。
- A1–A4 每个 MoE 层 42 slots；A5–A7 复用各模型既有 profile。
  总预算 DeepSeek 1092 / Qwen 2016，分层 slots 不依赖 updater。
- A0 的 routed GPU cache 为零；非 routed 参数（含 DeepSeek dense 第0层和 shared experts）在 GPU。
- A0–A5 禁用 updater 及其启动成本校准，逐请求检查缓存未变。
  A6/A7 启用完整 updater，启动校准与预热可能更新缓存，实际状态全部留档。

执行顺序：DeepSeek 冒烟 → Qwen 冒烟 → 两者完整性审计通过 → DeepSeek MT80 → Qwen MT80。
每套仍有8档；冒烟每档10条，正式每档80条，共160+1280=1440计时请求，均为单次运行。

冒烟沿用源索引0,4,8,…,36，ignore_eos=True，固定512输出。
正式MT80为源索引0…79的全部80题首轮，8类各10题，ignore_eos=False，最多512输出。
不是官方两轮质量评分，不增加第二轮或外部judge。质量告警只记录，不阻止技术审计通过后的MT80。

统一资源：GPU1 / CPU0–63 / NUMA0 / KT16 / BS1 / context4096 / KV25×256；
greedy，seed=42+源索引。每档独立进程，档内缓存连续；每阶段重新初始化模型及缓存。
两阶段使用同一冻结源代码和模型配置；只改变请求集合与EOS策略。
每档预热32 tokens（ignore_eos=True），不计入请求时间。

## EOS 正确性与指标

本版本先修复 speculative accepted draft 前缀中间出现EOS仍继续输出的问题。
只在已接受前缀或verify补充token的有效EOS处停止；被拒绝draft的EOS不能终止请求。
在引擎提交处裁定输出/KV边界，不事后裁剪结果；本轮实际draft/verify时间全部计入decode。
ignore_eos=True保持旧行为。trace保留原accepted_draft_tokens（verify接受统计），
新增committed_draft_tokens、emitted_bonus_tokens、emitted_tokens、eos_terminated。
实际长度守恒改为首个prefill输出token + 各轮emitted_tokens。

TPOT=1000×总decode秒数/Σ(实际输出tokens−1)，实际生成的终止EOS计入输出token。
仅首token即EOS的请求保留，TPOT为null，不记作0，也不纳入请求级分位数；
如整档均无decode则该档TPOT为N/A。有效接受率采用实际提交draft数/实际drafted数，
原始verify接受率另存。报告同时列出平均/总输出长度、EOS停止数、达到上限数和有效TPOT请求数。
排除加载、成本校准、Graph capture、prefill、预热。不混合冒烟和正式结果或直接归因比较。

## 验证与监控

启动前验证新A5配置、A4→A5 / A5→A6相邻差异、同缓存预算、1/7-token eager算子一致性。
运行中检查Graph路径、updater真实提交、静态缓存、驻留权重、逐轮K及EOS/输出守恒。
冻结源代码、配置、输入和模型文件元信息。每30分钟低频监控；资源被占用则等待。
异常停止队列并保留现场；已完成档位只有原始请求/trace哈希一致时才跳过。
未完成档位不能直接续接或覆盖，须另建尝试目录并整档重跑。

结果按 {smoke,mt80}/{deepseek,qwen}/runs/ 分目录。
每模型每阶段有summary.csv、report.md、outputs.json、quality_flags.json及审计。
每阶段合成一张含两模型子图的八档累加图（png/pdf/svg）；正式图独立于冒烟图。
根目录最终有完整CSV和两个阶段报告链接。

```bash
/home/linke/miniconda3/envs/nano_moe_refactor/bin/python experiments/ablation_slots_first_k6_20260924/batch.py --output results/ablation_slots_first_k6_20260924 --prepare-only
/home/linke/miniconda3/envs/nano_moe_refactor/bin/python experiments/ablation_slots_first_k6_20260924/batch.py --output results/ablation_slots_first_k6_20260924 --detach
```
