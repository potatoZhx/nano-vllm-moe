# 验证记录

2026-09-21 实现后：

- 相关回归：77 passed（零缓存、all-CPU verify、slot allocation、KT backend、DeepSeek support、v2 ladder/profile）。
- DeepSeek-V2-Lite 真实模型预检：GPU1、KT AVX2 BF16、16线程。26层 routed GPU权重0字节，fallback权重0字节；shared experts 899,678,208字节留在GPU。
- 固定输入 n=1 和 n=67（KT单次容量32）：新CPU路径和已有KT forward逐值一致；eager及3次CUDA Graph replay最大绝对误差均0。67-token测试跨三个CPU chunk。
- 预检输出：`results/ablation_v2_mt40_20260921/preflight/deepseek_A0/`。正式前仍要求两模型12档烟测全部通过。

2026-09-21 03:09 UTC 更新：

- 两模型12/12档实机烟测已全部完成；四个零缓存baseline均通过BF16 reference、长prefill分块和CUDA Graph数值检查。
- 跨档检查：A0/A1 routed GPU权重为0；各模型A2–A5活跃权重字节相同；A2/A3初始驻留相同、A4/A5初始驻留相同，容量变化前后的专家排序前缀一致。证据见输出目录 `smoke_checks.json`。
- DeepSeek ShareGPT64条校准已完成，物理层1–26分配38–48 slots，总1092，profile冻结。12档正式MT40从Qwen A0启动，尚不能视为正式测量完成。
- 最终相关回归CPU补跑：77 passed、1 skipped（CUDA不可见）；此前GPU相关检查已通过。另以合成480请求验证最终报告审计及PNG/PDF/SVG生成，通过；合成数据不计入正式实验。

全量仓库测试并非全绿：原始收集因缺失 `benchmarks.scripts` 和 `build_random_cache_dataset` 中断。排除这两个收集失败文件，以CUDA不可见方式补跑：1066 passed、238 skipped、15 failed、28 errors、49 subtests passed。
其余问题包括缺失旧 `examples/benchmarks` 文件、旧 reroute artifact，以及未标记skip的测试仍要求CUDA。旧artifact缺失已单独复现；此次不修改无关测试/旧实验依赖。不能将此记录解读为全量测试通过。

实验监督进程每30分钟记录一次活跃worker状态，进程退出即时处理。阶段失败保留日志并终止后续测量，不自动更改实验配置；成功结束自动审计并生成汇总图表。逐token一致不作通过条件，质量与运行完整性分开报告。
