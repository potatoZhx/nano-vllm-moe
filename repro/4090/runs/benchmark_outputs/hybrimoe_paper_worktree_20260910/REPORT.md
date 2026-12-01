# HybriMoE 原生论文路径 worktree 测试

结论：已实际进入作者仓库的混合专家执行路径，但输出正确性未通过，不能作为有效 baseline 性能结果。原主工作目录和既有实验保持不变；不绑核实验已按用户要求停止。

## 环境与配置

- Worktree：/home/linke/HybriMoE-paper；branch test/paper-path-20260910；base commit 508a85b。
- 使用原配置 ktransformers/optimize/optimize_rules/DeepSeek-V2-Chat-gpu.yaml，没有改 YAML。
- 本地模型为 DeepSeek-V2-Lite base；Q4_K_M GGUF 位于 /data1/models。该 GGUF 实际包含 Q4_K、Q5_0、Q6_K、Q8_0、F32 张量，并非所有张量都是4bit。CPU专家直接使用GGUF类型，GPU专家通过原生Marlin再次量化为4bit。
- GPU2、CPU允许范围64–95、16计算线程；CUDA Graph关闭；greedy、raw HumanEval prompt、最多128 tokens；缓存每层16。复用已有 baseline_hybrimoe 环境及编译扩展，没有重建CPU内核。
- 测试脚本使用仓库模型、优化器、KExpertsMarlin、KExpertsCache及生成工具；仅在脚本中处理本地base prompt、测时、只读调用计数和Transformers新版本缺少_get_logits_warper的greedy兼容接口。

## 最小源码修改

完整补丁：compatibility_and_index_fixes.patch，合计17行新增、2行删除。

1. utils.py：本地GGUF的split K/V投影重组为模型要求的kv_b，并校验形状（原始加载失败）。
2. custom_gguf.py：Q5_0 GPU解码未实现，回退至仓库现有CPU解码器，再搬到目标设备。
3. experts.py：calc_experts将HSS输出专家ID映射回原始router权重位置。原实现返回hit/miss各自局部索引，可能将错误权重分配给CPU专家。没有改变HSS的CPU/GPU分配决策、评分策略或预取算法。该修复从attempt5开始生效。

索引回归测试 tests_local/test_routing_positions.py 已通过混合命中、全命中、全未命中情况。新测试脚本位于 tests_local/，未复制任何先前撤回的自定义调度后端。

## 实验结果

| 运行 | 配置 | 结果 |
|---|---|---|
| attempt1 | 原配置/原源码加载 | 缺少合并KV张量，失败 |
| attempt2 | KV兼容 | Q5_0 GPU decoder未实现，失败 |
| attempt3 | 加载兼容完成 | 模型已加载；Transformers接口不兼容，生成失败 |
| attempt4 | 原调度，prefetch=2 | 请求完成，128 tokens，TPOT116.83ms；输出未通过测试，监测到12,386个输出索引位置不匹配（含CPU/GPU位置；GPU位置并非都被消费） |
| attempt5 | 索引修复，prefetch=2 | 索引错配0；生成6 tokens的return False，HumanEval/0断言失败；TPOT165.20ms，仅诊断 |
| attempt6_readme_prefetch0 | 索引修复，README预取关闭 | 3条请求完成，但提取目标函数后0/3通过测试；不能用作有效性能基准 |

最后一轮输出分别为 return False、调用input()拼接字符串、return float('inf')。排除后续新函数及截断片段后，目标函数本身仍失败，问题不仅是128-token截断。prefetch=0仍失败，不能归因为开启预取。尚未确定剩余错误来自哪一处实现、量化或本地权重适配；没有证据将错误单独归因于4-bit。

## 真实调用证据

attempt6共6812次KExpertsMarlin.forward / calc_experts，CPU分配7041次、GPU分配37701次，6734次混合调度；评分缓存替换17013次，routing_position_mismatches=0。计数包括prefill、decode和原工具可能的预热，不是独立token数。

prefetch=0时prefetch_expert仍被调用6734次，但不预取专家，不能把方法调用次数当成实际预取量。attempt4/5的prefetch_size=2实际启用了仓库下一层预取流程。

该仓库HSS使用固定时间系数，prefill调度走全GPU分支，预取是下一层高分专家策略；不能把它描述成论文全部细节（如三层impact-driven模拟）的严格复现。本次测试目标是使用仓库自身路径，没有重写成另一套实现。

## 文件

- attempt6_readme_prefetch0/results.jsonl：原始输出和诊断计时。
- attempt6_readme_prefetch0/target_function_validation.json：目标函数测试失败证据。
- 各次 path_probe.json：真实调用次数、cache配置和命中记录。
- run_readme_path.sh：复现命令，要求传入新的输出目录，避免覆盖证据。
- compatibility_and_index_fixes.patch：最小补丁。

此前约24–25ms来自CPU路由专家+CUDA Graph路径，和本次原生混合路径的权重、调度及计时不同，不能直接作为同配置加速比。后续需要先定位并解决输出错误，再做正式TPOT比较。本次未启动全量数据集测试。
