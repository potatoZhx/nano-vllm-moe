# DeepSeek 累加消融结果解读（2026-09-21 复核）

六档已于 2026-09-20 14:40 UTC 完成，每档 MT-Bench 前 40 条、各一次，
共 240 条、122,880 个输出 token。本次没有重跑实验或修改默认配置。

复核了 534 份已记录 SHA256 的测量文件，均未改变；从逐请求 decode 时间
重算的六档 TPOT 与原汇总一致。每档 40 份 request、40 份 trace 齐全，
长度和运行校验无报错，每档抽检 37,128 个驻留权重值全部一致，pending
transfer/feedback 均为零。以上是运行完整性检查，不是回答质量评分。

## 核心结果

| 累加配置 | TPOT（ms/token） | 相比上一档 TPOT |
| --- | ---: | ---: |
| A0 Offload eager | 62.967 | — |
| A1 + CUDA Graph | 20.265 | -67.82% |
| A2 + Cache-only draft | 18.542 | -8.51% |
| A3 + Round-robin rerouting | 19.166 | +3.37% |
| A4 + Updater，固定 K4 | 14.125 | -26.30% |
| A5 + Dynamic K3–6 | 14.198 | +0.52% |

所有档均开启最新 fused-QKV、route-plan、route-GEMM 优化，本轮不隔离
三个内核各自的贡献。TPOT 不含 prefill、初始化、校准及 warmup。

## 可以据此得出的结论

1. CUDA Graph 是最大的单步收益：62.967 → 20.265 ms，加速 3.107×；
   40/40 条请求均更快。这直接支持将 CUDA Graph 紧接 Offload 的累加设计。
2. DeepSeek 的 cache-only draft 在这组数据上已有收益：降低 TPOT 8.51%，
   31/40 条请求更快，接受率为 82.89%。
3. 当前 round-robin rerouting 没有正向增益：接受率仅由 82.89% 升至
   83.80%，但 TPOT 增加 3.37%，仅 4/40 条请求更快。A2/A3 的完整输出
   40/40 相同，可以排除这两个配置之间生成内容不同的影响，但仍只有一次进程测量。
   该结论针对本轮 round-robin 对照，不能推广为所有 rerouting 策略无效。
4. Updater 是 graph 之后最大的收益项：TPOT 降低 26.30%，40/40 条更快；
   接受率由 83.80% 升至 94.26%。这一档启用的是整套 direct-active updater
   及成本校准，不能把全部差值归因于一个单独的传输操作。
5. 本轮最低 TPOT 是 A4 固定 K4，而不是 A5。A4 为 14.125 ms，A5 为
   14.198 ms，仅相差 0.073 ms（0.52%）；A5 有 19/40 条请求更快。
   应写成“Dynamic K 在当前 DeepSeek/MT-Bench 设置下未显示额外收益、与固定
   K4 接近”，不能把它写成加速，也不能用单次测量证明它稳定劣于固定 K4。

完整方案 A5 相对 eager Offload 加速 **4.435×**，相对 Graph Offload 加速
**1.427×**。本轮最快的 A4 分别为 **4.458×** 和 **1.435×**。

这与 Qwen 那一轮的 Dynamic K 正向结果不同，说明该组件收益依赖模型和
工作负载。保留两组各自结果，不改成每个累加步骤都变快的叙述。

## Dynamic K 的实际行为

| 指标 | A4 固定 K4 | A5 Dynamic K3–6 |
| --- | ---: | ---: |
| 平均实际 K（含尾部截短） | 3.983 | 3.738 |
| MAL（accepted / verify rounds） | 3.755 | 3.502 |
| draft 接受率 | 94.26% | 93.69% |
| drafted tokens | 17,124 | 16,971 |
| verify rounds | 4,299 | 4,540 |

A5 约 60.11% 的轮次选择 K3。相比 A4，起草 token 总数仅减少 0.89%，
验证轮数增加 5.61%。这些统计与“减少草稿长度没有获得净收益”的观察一致；
没有额外做算子耗时归因，不能仅凭这些数量确定各项开销的贡献。

## 质量观察：不以逐 token 一致为通过条件

按用户确认的标准，输出 token 差异本身不判失败。但是质量抽查并非完全正常：

- A5 有 30/40 条命中长行重复告警、38/40 条生成额外 `User:` 回合；A0 也有
  32/40 条重复告警、37/40 条额外 `User:` 回合。所有档均无 Unicode 替换乱码。
- sample 112 应为 `8000 + 4000 = 12000`；抽查的 A0/A1/A4/A5 初始回答
  均为 `$4000`。这不是单纯的回答结束后多生成了重复内容。
- sample 119 应为 `5×20 + 3×30 + 2×45 = 280`；A0 初始回答 `$225`，
  A1/A4/A5 初始回答 `$240`。
- sample 82 要求代写征求主管意见的邮件，而 A0/A1/A4/A5 初始回答均误解为
  让模型直接提供报告反馈；sample 120 则续写成客服对话而没有直接解题。

这些问题也见于 Offload 对照，不能据此归因于 speculative；同样不能写成
“已验证输出质量正常”。本轮固定 512 token、ignore_eos=True，并沿用简易
first-turn formatter，定位是性能测试。若需要质量结论，下一步应另做正常
EOS 停止、正确模型/对话模板、足够输出预算的对照评估；本轮未额外执行，
也未擅自修改模型或重新跑六档。

本轮按 DeepSeek 原生规则显式补 BOS，与 9 月 19 日外部 tokenizer 直接
编码的历史协议不同，不能把历史 14.092 ms 当作本轮同输入的对照。

## 证据与产物

- [完整自动报告](../../results/deepseek_ablation_mt40_20260920/report.md)
- [汇总 CSV](../../results/deepseek_ablation_mt40_20260920/summary.csv)
- [PNG 图](../../results/deepseek_ablation_mt40_20260920/ablation.png)、[PDF 图](../../results/deepseek_ablation_mt40_20260920/ablation.pdf)
- [审计](../../results/deepseek_ablation_mt40_20260920/audit.json)、[文本信号](../../results/deepseek_ablation_mt40_20260920/quality_review.json)
- [全部生成文本](../../results/deepseek_ablation_mt40_20260920/decoded_outputs.jsonl)

每档仅一次，不提供运行间置信区间；P50/P90 是请求间分布。固定 K4 是指定
对照，不代表已经搜索并证明全局最优 K。建议在论文中强调 Graph 和 Updater
的实测贡献，并如实报告当前 rerouting 与 Dynamic K 的无增益结果。
