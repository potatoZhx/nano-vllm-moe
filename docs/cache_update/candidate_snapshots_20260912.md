# 锁外构建候选版本

`predictive_candidate_snapshots=true` 要求同时启用 candidate streaming、lazy rank、
metadata early publish。profile 为 `qwen_cache_update_snapshots`，保持所有选项默认关闭。

metadata worker 先在原 runtime 锁内更新 canonical index，复制受影响 segment 的
entry map 与 layer generation；随后释放锁，克隆候选数值并构建静态有序索引；最后
短暂重新取得锁，将完整 segment 的 entries、顺序、readiness generation 一起替换。
预取边界始终查询上一份完整的 published index；新版本构建期间仍可取旧 draft/history。
新版本的排序不占 runtime 锁，但 Python 工作仍可能争用 GIL，需正式 TPOT 验证。

canonical index 负责 history 累积、confidence、原 admission/protection 读数；published
index 负责候选选择。缓存资格在查询开始时冻结，实际 reservation 继续实时核验。
此次没有移动权重/LUT 写入、没有在后台直接发起 CUDA publication，也没有提前释放
metadata host buffer。ground-truth/controller 统计仍遵守原消费和完成边界。

版本边界：

- 新 draft round 增加 epoch，清除已发布 draft view；旧 round 尚在构建的结果拒绝安装。
- 每份 capture 具有单调 sequence；旧结果不能覆盖较新 segment，其他 segment 不受影响。
- 空/all-hit draft 也发布 readiness，避免把“已就绪但无缺失”误当成还未就绪而使用 history。
- 候选数值由 worker 克隆持有；原 history 继续 decay 不会悄悄修改已发布视图的分值。
- layer/expert 的 freshness 统计以实际发布的版本为准，不能用正在更新的 canonical
  generation 冒充已经被主线程消费的版本。

捕获阶段仅浅复制 map。该安全性依赖当前单个 metadata worker 是 score/count/source/
confidence 的唯一写者；主线程只能读取这些值、清空 round 容器、改变 cache 资格。
未来若并行多个 metadata worker，必须在 capture 中复制数值或实现版本化写入，不能
直接复用本约束。数值克隆后才安装；主线程不得从 published index 中修改预测字段。

CPU 检查 184 passed、17 subtests passed。特别用 barrier 暂停锁外 builder，验证主线程
在 builder 未完成时可以取得 runtime 锁并消费旧 view；同时覆盖新 round 在准备期间
开始、旧 prepared 结果晚安装、部分 layer 就绪、全命中清空、prefill 初始回退以及
canonical 后续更新不污染已发布值。日志和源码哈希见
`candidate_snapshot_cpu_validation_20260912/`。GPU 权重/LUT probe 与正式 ABBA 待执行。

计时新增 candidate_snapshot_capture_ms/build_ms/swap_ms；capture/swap 包含各自取锁
等待，build 是锁外主机耗时。不能将这几个计时直接相加当 GPU stall。
