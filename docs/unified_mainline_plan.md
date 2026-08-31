# nano-vllm-moe 统一主开发线计划

## 总体目标

- 从 `3979ea5` 创建 `/home/linke/nano-vllm-moe-unified` 和分支 `integration/unified-mainline`。
- 合入完整 DeepSeek-V2-Lite、`dynanmick@618b306` 最终仍存在的功能，以及 `exp/cached-eval-v2@c4790f5` 实验工具链。
- `single-weight` 维持现有 B2/B4/B7a 移植结果。
- 最终形成无 merge、无独立 fix 提交的线性历史。

提交规则：

- 一个提交对应一个正确、完整、可使用的功能。
- 功能所需的兼容修改、错误修正、测试和文档全部进入同一提交，不拆出后续 fix。
- 如果后续发现问题，修复后 amend/fixup 回所属功能提交，并重新运行该提交及后续受影响的验证。
- 文档不得留“待验证”占位；获得真实结果后才能提交。

## 配置接口

建立引擎级 TOML 配置：

- `configs/options.toml`：所有用户配置项的类型、默认、choices/range、模型适用性和 CLI 名称。
- `configs/models/`：Qwen3-30B-A3B、DeepSeek-V2-Lite 的本机最快默认方案。
- `configs/experiments/`：dynanmick 与 CACHED 的默认关闭实验方案。

统一接口：

- CLI：`--config auto|generic|<profile>|<path.toml>`，所有非派生引擎项都能通过 CLI 覆盖。
- Python：`LLM(model, config="auto", **overrides)`。
- 优先级：CLI/kwargs > 指定方案 > 模型自动方案 > 基础默认。
- `auto` 根据 HF `model_type` 和硬件选择模型方案；硬件不匹配时要求显式选择 `generic`。
- 提供 `--print-config-options`、`--dump-effective-config`。
- 保留 `--optimized-config` 兼容别名；与 `--config` 冲突时明确报错。
- 自动测试确保配置文件、flat `Config` 和 CLI 的用户字段完全对应。

## 线性提交序列

1. `refactor(config): add model-aware file-driven engine configuration`
   - 完整配置解析、CLI/Python 接口、兼容入口、配置覆盖测试和配置文档。
   - 验证文件驱动的 Qwen 默认与 `3979ea5` 原默认参数完全一致，并运行真实性能对照。

2. `feat(deepseek): add complete DeepSeek-V2-Lite support`
   - 在一个提交中合并原 `5b13ac3` 和 `d16cece` 的全部内容。
   - 包含 MLA/YaRN、dense 首层、routed/shared experts、权重/KV、heter/spec、CUDA Graph、fixed-K=4、离线 profile、连续 MoE 层映射和 predictive prefetch。
   - 文档包含官方 greedy 对照、单卡正确性、graph/prefetch 计数和 TPOT。

3. `feat(cache): support explicit per-layer expert slot allocation`
   - 完成 Config/CLI、loader、容量校验、分桶编译约束和测试。
   - 作为实验功能默认关闭；只要求功能与错误处理正常。

4. `feat(profile): add the complete dynanmick profiling toolchain`
   - 合并 NVTX、CUDA profiler range、torch/nsys、verify-length bucket、fine-grained publish/submit/segment 指标。
   - 将 `is_last_segment=is_last` 的统计正确性修正直接纳入该提交。
   - profiling 默认关闭；验证关闭路径无行为变化，开启后指标、trace 和计数正确，不要求 TPOT 改善。

5. `feat(verify): complete CUDA graph buckets from draft limits`
   - 自动补齐 `max_draft_tokens + 1`，报告 effective buckets 和 graph hit。
   - 正确性验证覆盖固定/动态 K、显式 bucket 覆盖和非法配置。
   - 真实 A/B 验证 graph fallback 消除及 TPOT。

6. `feat(cache): add the device scalar-copy publication mode`
   - 完成 Config/CLI、与 fused LUT 的互斥规则、cache state-equivalence 和 CUDA 生命周期测试。
   - 作为实验方案默认关闭，只验证功能正确。

7. `feat(cache): add batched deferred publication`
   - 保证批量提交后的最终 host/device mapping 与逐 ticket 顺序提交一致。
   - 覆盖同层重复驱逐、同 expert 重新映射、无 ready ticket 和 CPU fallback。
   - 实验功能默认关闭，只验证功能正确。

8. `feat(verify): add compact GPU-route execution`
   - 完成固定图形状、inactive tail 清零、确定性 route 顺序和数值对照。
   - 实验功能默认关闭，只验证 eager/graph 路径正常。

9. `feat(verify): add all-CPU expert verification`
   - 完成 Qwen 适用性限制、force-all-CPU routing、metadata、graph 和 kt_direct 测试。
   - 实验功能默认关闭，只验证功能正确。

10. `feat(verify): decouple graph and metadata segment sizes`
    - 完成 verify graph segment override、逻辑 metadata 边界、host-buffer sizing 和 round lifecycle。
    - 实验功能默认关闭，只验证 segmented/full-graph 两条路径正常。

11. `feat(prefetch): add post-replay verify submission scheduling`
    - 完成 submit-after-replay、timing-block、锁和事件生命周期。
    - 不保留 dynanmick 已撤销的 async-submit 实现。
    - 实验功能默认关闭，只验证功能正常。

12. `feat(experiments): restore the CACHED E1/E5 workflow`
    - 一次性交付资源守卫、消融阶梯、A5 主结果入口、结果收集器和 dry-run/smoke。
    - 更新 refactor 后路径、统一配置和 artifact 引用。

13. `feat(experiments): restore CACHED E6 sensitivity`
    - 完整 cache/K 两轴、动态参考、OOM/失败记录和结果收集。
    - 只运行 smoke 验证，不刷新完整论文结果。

14. `feat(experiments): restore CACHED E2-E4 analysis`
    - 完成 acceptance/K、cache behavior 和 latency breakdown 聚合。
    - 使用 smoke profile fixture 验证 CSV 内容和缺失字段处理。

15. `feat(experiments): restore CACHED E7 overhead analysis`
    - 完成在线计数、离线聚合和 boundary benchmark 接线。
    - 验证功能与输出格式，不以性能改善为要求。

16. `feat(experiments): add the complete CACHED driver and plotter`
    - 将外部绘图能力收回仓库，提供一键 driver、阶段选择、恢复运行和本地 PNG/PDF。
    - 完整 dry-run 加一次小样本 smoke chain。
    - Git 不提交生成结果。

17. `perf(config): select the fastest validated model defaults`
    - 对生产级候选进行单轮 A/B。
    - 候选 TPOT 低于控制组且通过语义/输出校验即可进入该模型默认，不设最小收益比例。
    - 实验/profile 功能不参与默认选择，始终保持关闭。
    - 多个生产候选改善时采用逐项加入、再逐项移除复核，默认选择所有已测组合中 TPOT 最低者。

18. `docs: rewrite README for the unified mainline`
    - 重写双模型功能矩阵、配置方式、最快默认、Python/CLI 示例、依赖、实验入口、结果复现、目录结构和限制。
    - 更新 docs 索引，但不包含未验证的性能宣称。

## 每个提交的验收与文档

每个功能提交同时增加或更新一份功能文档，必须包含：

- 来源分支和原提交。
- 功能边界、配置项、默认状态及适用模型。
- 正确性测试命令和实际结果。
- 结果输出目录。
- 生产功能的性能命令、控制组/候选 TPOT、默认决策。
- profile/实验功能只记录功能验证结果，并明确“不参与生产默认性能选择”。

正确性门槛：

- 语义保持型实现：temperature=0 token IDs、cache mapping、route 顺序和关键计数一致。
- 策略型实现：logits/route 数值测试通过，生成结果通过标准 sampling、长度和异常输出校验。
- DeepSeek：官方 greedy 前缀一致，heter/spec eager、CUDA Graph、CPU offload 和 predictive prefetch 全部实机通过。
- 不允许提交 crash、CUDA assert、mapping 不一致或只完成部分接线的实验路径。

性能门槛：

- Qwen：GPU2、`taskset 64-96`、MMLU-Pro 24 请求、512 tokens；最终默认不比文档 `26.959701 ms/token` 慢超过 2%。
- DeepSeek：单 RTX 4090、fixed-K=4、64 tokens；最终默认不比文档 `22.119 ms/token` 慢超过 2%。
- 生产候选采用用户指定的单轮 TPOT 改善规则。
- profile、dynanmick 实验模式和 CACHED 工具只要求功能正常，不要求性能测试。

最终测试：

- 配置 schema/CLI/Config 覆盖测试全部通过。
- 所有新增定向测试通过。
- 全部现有 `tests/` 不得新增失败；相对 `3979ea5` 的既有失败指纹只能减少。
- 两模型最终默认配置重新跑性能门。
- CACHED 完成 dry-run、各入口 smoke、聚合和绘图验证。

## 其他约束

- CACHED 完整实验语义只承诺 Qwen；通用资源、收集和绘图组件可用于 DeepSeek。
- 不训练 DeepSeek acceptance predictor，DeepSeek 保持 fixed-K=4。
- Raw results、CSV、图片和 profile 继续放在忽略的 `results/`；Git 只提交代码和文档，文档记录路径及关键结果。
- 最终停留在 `integration/unified-mainline`，不更新或推送 `main`。

## 结果文件卫生补充约束

- 错误、失败、受干扰或配置无效的实验结果源文件，在问题定位并完成有效复验后删除。
- 文档保留失败过程、原因、修正和有效复验位置，不保留无效原始 artifact。

## 实施前主线能力审计补充约束

- 每个计划项在修改代码前，必须检查当前统一主线的实现、调用链、配置、测试和相关历史提交。
- 审计结论区分为“已完整实现”“部分实现”“尚未实现”，并写入全过程跟踪文档。
- 已完整存在的能力不重复实现；部分存在时仅补齐缺失闭环，并回归已有路径，避免从来源分支机械覆盖主线后续优化。
- 来源提交只用于确认最终仍需保留的语义，不优先于当前主线中已经演进且验证过的等价实现。

## 实验资源与运行方式补充约束

- 单卡实验不强制占用某个固定 GPU；任一空闲、干净且不会与其他任务相互干扰的单卡均可使用。
- CPU 核数和亲和性必须满足对应实验口径；并行实验的 GPU 与 CPU 资源不得重叠或相互干扰。
- 满足上述隔离条件时允许并行运行实验。
- 长时间实验优先以后台进程运行，并落盘保存日志、PID、命令和退出状态，避免终端或连接中断造成实验白跑。
