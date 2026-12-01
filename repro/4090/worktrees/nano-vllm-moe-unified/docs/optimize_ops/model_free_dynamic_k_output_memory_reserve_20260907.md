# Training-Free Dynamic-K：输出长度泛化与 fallback 显存自适应（2026-09-07）

## 1. 节点目标

本节点开始真实验证上一节点加入的 output-length workload 轴，并修复长输出暴露的系统容量问题。
要求仍是同一个 Qwen/DeepSeek continuous dynamic-K 算法，不按模型、cache ratio、输出长度、GPU
或服务器增加 controller 参数。

两张矩阵均从干净提交 `2398cb63fbc43b6b8e5b94e9ea96058f20561cf1` 启动，使用约 20%
expert cache、完整整数 fixed-K oracle、两轮顺序平衡和真实 verify-bucket warmup：

- Qwen：MMLU-Pro offset 24，8 requests × 64 output，K=1..9，GPU 2 / CPU 64--96；
- DeepSeek：MMLU-Pro offset 48，16 requests × 128 output，K=1..6，GPU 1 / CPU
  16--23,33--56。

## 2. Qwen E139：有效输出长度证据

结果根目录：

```text
results/model_free_dynamic_k_optimization_20260907/
  e139_qwen_capacity020_output064_full_oracle_matrix/
```

`matrix_summary.json` 给出：

| 指标 | 结果 |
|---|---:|
| dynamic 聚合 TPOT | 36.015531 ms/token |
| fixed oracle 聚合 TPOT | 36.742167 ms/token |
| 每轮 fixed oracle | K3 / K2 |
| 每轮 dynamic 相对 oracle | +0.325571% / -3.906132% |
| paired 几何 delta | **-1.813076%** |
| 最差单轮 delta | +0.325571% |
| 5% gate | 2/2，通过 |

16 个 case-request 全部有效。动态实际选择覆盖所有正整数 K=1..9，直方图为
`{0:9,1:140,2:55,3:33,4:22,5:44,6:6,7:10,8:2,9:11}`；因此该收益不是离散候选或人为
length 边界造成的。

组件诊断也完整保留：selected acceptance bias/MAE 为 `-0.065429/0.235047`；base
acceptance 为 `-0.007359/0.224540`；route acceptance 为 `-0.048615/0.258963`，route
accuracy gate 只在 76/219 个有信号 action 生效。verify warm bias/MAE 为
`+0.620684/7.819751 ms`；step-aligned route cost 把 MAE 从 `16.144039` 降到
`14.152321 ms`，改善 **12.34%**。

## 3. DeepSeek E140：无效 OOM 与根因

结果根目录：

```text
results/model_free_dynamic_k_optimization_20260907/
  e140_deepseek_capacity020_output128_full_oracle_matrix/
```

repeat 0 的 fixed K1..K6 均完成且 16/16 requests 有效，TPOT 分别为
`41.544479/42.067363/43.748587/48.701572/51.966256/56.337398 ms/token`。随后 dynamic
完成 8/16 requests 后 OOM，所以 E140 **不是性能证据，也不能判断 predictor 退化**。

日志显示 KV cache 使用 185 个 81 MiB block；失败时 GPU 只剩 11.75 MiB，legacy fallback
在 `heterogeneous.py:_compute_gpu_fallback_outputs` 尝试把一个 `gate_up` 张量复制到 CUDA，申请
12 MiB 失败。CPU expert execution 已启用时没有常驻 `GpuFallbackWorkspace`，但 CPU backend
遇到暂不支持的 route shape 仍可能回到这个逐 expert GPU 路径。原 KV sizing 不知道这项瞬时
需求，CUDA Graph 捕获后会把剩余空间耗尽。

## 4. 通用修复

`ModelRunner` 在 expert pool 加载后扫描实际张量，取任一 loaded expert 最大的
`gate_up + down` 字节数。仅当以下条件同时满足时，将它折算为 KV reserve：

1. CPU expert execution 已开启；
2. CPU expert pool 非空；
3. 没有已分配、已由 memory stats 计入的常驻 GPU fallback workspace。

预算采用：

```text
raw_blocks = floor(available_bytes / block_bytes)
reserve_blocks = ceil(max_expert_fallback_bytes / block_bytes)
usable_blocks = max(0, raw_blocks - reserve_blocks)
```

必须显式减去向上取整后的 block，而不是先从 available bytes 减去张量字节再整除；后者可能因
原有余数仍得到相同 KV block 数，无法保证释放真实显存。日志新增 `raw_blocks`、
`fallback_reserve_mib` 和 `fallback_reserve_blocks`。按当前 BF16 形状，DeepSeek/Qwen 的单
expert 瞬时权重分别约 16.5/9 MiB，都会自动预留一个各自大小为 81/24 MiB 的 KV block；算法
不含模型名或显存容量判断。

没有 CPU fallback 风险的 standard path 和已有常驻 workspace 的 heterogeneous path 保留原
KV block 数。可用 block 被 reserve 耗尽时，启动阶段会报告 raw/reserved blocks，而不是在请求
中途 OOM。

## 5. 测试与当前决策

定向测试：

```bash
/home/linke/miniconda3/envs/nano_moe_refactor/bin/python -m pytest -q \
  tests/test_model_runner_memory_reserve.py \
  tests/test_model_runner_cache_strategy.py \
  tests/test_model_runner_spec_modes.py
```

结果为 `24 passed`，覆盖实际 shape/dtype 计数、跨层最大 expert、不重复 reserve、无 CPU
execution 保持旧行为、向上取整、多 block 和非负预算；`py_compile` 与 `git diff --check`
通过。

接受 E139 作为 Qwen 新 output length 的泛化证据；拒绝 E140 作为性能证据。下一节点必须从
本修复的干净提交重跑 DeepSeek output=128 完整矩阵，同时对 Qwen 至少做 paired 回归，确认少
一个 KV block 不改变同一 shared dynamic-K 的 5% 合同。生产 `auto` 暂不改变。

后续闭环：干净提交 `59b0e68` 上的 E141/E142 已按上述要求完成，DeepSeek/Qwen 严格 paired
oracle delta 为 `-0.855%/+1.359%`，四轮全部通过；详见
`model_free_dynamic_k_output_generalization_validation_20260908.md`。
