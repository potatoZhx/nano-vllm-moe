# 已发布候选的按需消费与提前发布

新增可插拔选项，均默认关闭：

- `predictive_candidate_streaming`：复用 metadata 更新后的 static rank，合并至多三种
  已选择 source 的有序迭代器，预算耗尽即停止取用。LRU、LFU、signal、margin 仍沿用
  原 victim 和 reservation 路径；被拒后继续取下一候选，不因 top-k 过小而提前丢失机会。
- `predictive_metadata_early_publish`：draft 与 verify 的必需候选在 collect 后、诊断及
  控制器统计前发布。verify 原早发布选项仍有效；正常 observe 使用相同 generation 检查，
  draft M3 统计对已接纳的 layer snapshot 只消费一次。host lease 和 worker outstanding
  仍在全部工作完成后释放，未提前宣告控制器统计就绪。

profile：`qwen_cache_update_streaming`、`qwen_cache_update_early_candidates`、
`qwen_cache_update_published`（二者组合）。与 history backfill 暂不组合，配置校验拒绝。

`base + age_penalty * last_seen_step` 已是原 bounded-query 排序公式。统一线性年龄项
不改变顺序，按需路径不因 token 推进重排。TTL 和正分门槛在消费时检查；未来 step
的诊断查询回退到原 clamped-age 全量排序。更新/清空仍使缓存失效。

后续跨 TTL 审计发现一项生命周期差异：cursor 过滤过期项但保留累计，旧 eager
查询会删除访问到的过期项；再观测时的分数可能不同。单次候选/事务等价测试不
覆盖这一差异。明确的观测时清理选项及复现见
[history_expiry_20260912.md](history_expiry_20260912.md)。

查询开始时冻结各层 resident/pending 资格，避免循环中的驱逐将原本 resident 的专家
重新引入本批候选；每次实际提交仍检查当前 resident、pending、inflight。resident 已由
cache 的 dict 增量维护；pending 每层只收集一次，避免每候选扫描 40 个槽位。

默认异步路径已有最新 draft → verify history → prefill 回退，但共享 runtime 锁仍可造成
间接等待。当前版本减少重复排序及统计前的发布时间，尚未把所有索引构建移出锁。
候选 source 版本的实际成功提交现在区分 previous_call/current_call/older_call/future_call。
S3→S0 是下一调用的预取，允许使用当前调用已产生的 S0 信息；其余边界不能强求
metadata 每次恰好提前一个调用，worker 尚未就绪时继续消费较旧的已发布版本。

新增计时区分 worker runtime lock wait/hold、draft boundary lock wait、cursor next
耗时。开启 cursor 后，旧 rank_ms 只含准备，必须加看 cursor_ms；累计主机计时仍不能
直接相加解释为 GPU 关键路径。

CPU 等价测试覆盖 288 组 source 混合、LRU/LFU、三种 admission、draft/verify、rank
limit 配置的真实提交事务、generation、pending 与轮内保护；另检查 TTL、部分就绪、
跨轮迟到 metadata、查询中 eviction、线性年龄不重建等边界。日志及源码哈希保存于
`published_candidates_cpu_validation_20260912/`，保留开发中失败与最终修复记录。

12 层混合 8/96 个 unique expert、每次一次更新加取前三候选的 CPU 微测：
整体 1844→1190 µs，查询 691→43 µs。这不是 TPOT 收益，需独立 GPU ABBA。
128 个候选的 Python sort / heap top4 / 已有 NumPy 数组 / 转数组再选分别约
15.2 / 12.9 / 7.2 / 27.3 µs；1536 个约 268.9 / 130.5 / 55.2 / 282.4 µs。
数组已有时更快，临时转换会抵消收益；本轮先复用已拥有的顺序，避免再引入一套
需要维护的 NumPy score 数组。该微测使用完整 lexsort，未把边界并列不稳定的
argpartition 当作等价 top-k。
