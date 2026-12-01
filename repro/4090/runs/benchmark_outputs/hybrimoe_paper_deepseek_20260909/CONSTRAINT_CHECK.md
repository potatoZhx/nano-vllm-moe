# 现有实现与精度约束检查

用户要求：新增脚本/配置、使用仓库现有路径、不改变当前精度、不为论文修改实现。

结论：在当前 checkout 中无法同时满足。尚未交付可运行的新论文路径。

现有专家后端只有 KExpertsCPU、KExpertsTorch、KExpertsMarlin：

- KExpertsCPU：维持已有 CPU F16 权重/BF16 接口，但不调用动态专家调度。
- KExpertsTorch：forward 没有 calc_experts/HSS 调用，不能仅通过 YAML 获得动态 CPU/GPU 分配；且源码明确标为 untested，存在 list.dtype 等实现问题。
- KExpertsMarlin：当前唯一调用 calc_experts/HSS 的专家执行后端；构造器直接创建 KLinearMarlin，默认 num_bits=4，load 中执行 marlin_quantize。即使输入 GGUF 是 F16，也会将 GPU 路由专家转为 4-bit，违反保持现有精度的约束。配置无法把它的内部投影类替换成 KLinearTorch。

因此，非零 cache_size 和 prefetch_size 不能让 CPU-only 路径自动获得论文调度；把配置后端改成 KExpertsMarlin 则会改变精度。

收到用户约束后，新增的修补模块和 Marlin 草稿入口/配置已移出代码目录，保存在 withdrawn_drafts，仅供审计，不应运行。此前一次草稿加载失败（RecursionError），没有完成请求，也不计为验收。没有更改已有 experts.py、旧 benchmark 或旧 BF16 配置；SHA256 对照见 existing_implementation_unchanged.json。

证据位置：experts.py:322–357（Marlin 构造）；:450（调度入口）；:614–660（Torch 路径）；:1125–1130（调度分发）；linear.py:417（默认 4-bit）、:472（quantize）。

当前保留已经验证的旧精度路径，且明确不把它称为论文方法。继续完成新论文路径需要现有的非量化混合专家后端（当前 checkout 未提供），或改变“精度/禁止实现改动”中的至少一个条件。
