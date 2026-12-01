# 用新 verify history 填补空余 draft 预测

`predictive_history_backfill=false` 保留原行为。实验 profile 是
`qwen_cache_update_backfill`；尚未通过 Qwen TPOT 验证，不作为默认配置。

原 cyclic 算法在某层收到 draft metadata 后，完全选择该层的 draft index。
如果这些专家已缓存或 pending，则该层没有可传输候选；即使最近一次 verify
还有其他专家，也不会使用 history。这是一个有意保守的策略，不是没有消费 history。

新选项只在 draft iteration 打开期间改变候选列表：

1. 先建立完整的原候选列表，保持原排序；现有候选有绝对优先级。
2. 只考虑已有 draft snapshot、但没有可传输正分 draft 候选的层。
3. 该层 history generation 必须等于最后一次已经开始的 verify，专家本身也必须
   确实在该 generation 被观察到；衰减窗口中的更旧专家不参与补充。
4. 将该层最新已观察 draft snapshot 的因果 confidence 乘入 history confidence 后重新计算 priority。
   不修改 history index 内的 confidence 或条目；零 confidence 不会绕过门槛。
5. 将补充候选放在所有原候选之后，沿用原专家数、inflight、visible transfer budget。

该选项为 draft index 保留当前已缓存/pending 的路由专家，用于严格的 victim 保护。
补充候选不能逐出这些当前命中专家，也不能使用“全部受保护时仍选最旧专家”的软兜底。
若所有可用 slots 均受保护，则跳过。其他普通预取保持原 victim 规则。
该机制只改变选择，不改变 H2D → compute D2D → LUT 的发布顺序或 lease 生命周期。

当前要求 cyclic 模式与普通 `predictive_admission_policy="lru"`；信号/阈值 admission
的 resident-value 模型尚未覆盖混合来源，因此配置会拒绝该组合。
transfer-aware shadow profile/stop model 也尚未建模补充策略，会被拒绝。
LRU 或 LFU 的基础 recency/frequency victim 值仍由原 `cache_strategy` 决定。

新增 profile counters：`predictive_cyclic_history_backfill_candidate_count` 是所找到的
补充候选数；`predictive_cyclic_draft_submit_history_backfill_count` 只计成功传输提交。
二者不能互换，后者才说明实际使用了补充 history。

CPU 回归 108 passed、12 subtests passed；file-config schema/解析另 23 passed。
覆盖开关关闭、仅 draft 阶段、generation/专家 freshness、置信度 0/0.25/1、
保留原候选优先级及 rank limit、pending 去重、当前命中专家保护和迟到 metadata。
原始日志与命令说明在 `history_backfill_cpu_validation_20260912/`。

该策略不使 worker 更早完成，也不保证补充专家会在未来被用到。更多传输、严格保护
造成的候选扫描和 metadata index 中额外保存的已缓存专家都可能增加开销，必须用
完整且容量一致的 ABBA 测量 TPOT、accepted token、CPU route 比例与实际提交数。
