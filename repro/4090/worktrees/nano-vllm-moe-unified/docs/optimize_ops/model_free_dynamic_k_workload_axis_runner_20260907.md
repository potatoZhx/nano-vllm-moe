# Training-Free Dynamic-K：自动输出长度矩阵入口（2026-09-07）

## 1. 节点目标

此前 capacity matrix 能自动改变模型、cache ratio、请求数量和 offset，但 Qwen screen 固定为
128 output tokens、DeepSeek 固定为 64。为了用同一个 continuous dynamic-K 自动验证不同
输出长度，本节点给两层 runner 增加显式 workload 轴；它只改变实验编排，不修改 predictor、
MPC、runtime profile 或生产 `auto`。

同时修复 E135 暴露的自动化缺口：matrix 的端口基数与 cell offset 可能在子进程启动后才超过
65535。新入口在创建/启动任何 cell 前计算整张矩阵最后一个端口并 fail fast；直接 optimization
runner 也在 detach/执行前检查其全部 case/repeat 端口。

## 2. 实现

新增参数：

```text
run_model_free_dynamic_k_optimization.py:
  --qwen-output-tokens N
  --deepseek-output-tokens N

run_model_free_dynamic_k_capacity_matrix.py:
  --qwen-output-tokens N
  --deepseek-output-tokens N
```

`0` 保留历史合同；正整数覆盖值被同样传给该模型的全部 fixed-K 和 `model_free` case，不能只
改 dynamic 一侧。Qwen 历史 screen/gate 默认仍为 128/512，DeepSeek 默认仍为 64。

DeepSeek MMLU-Pro 保留 `max_input_tokens=448`，并自动计算：

```text
token_budget = max(512, 448 + output_tokens)
max_num_batched_tokens = token_budget
max_model_len = token_budget
```

因此例如 128-token 输出自动得到 576-token budget，无需为每个实验手写三项相互依赖的参数。
manifest 记录 override 与 matrix 的 effective output tokens。

端口验证使用实际模型 fixed case 数、额外一个 dynamic case、paired repeats 和每 cell 1000 的
确定性 offset 计算最大端口。范围不是自动 wrap，因为静默复用端口会破坏实验 provenance；
用户只需提供一个合法基数，runner 会在昂贵模型加载前明确拒绝不可能的计划。

## 3. 验证

定向测试：

```bash
/home/linke/miniconda3/envs/nano_moe_refactor/bin/python -m pytest -q \
  tests/test_model_free_dynamic_k_runner.py \
  tests/test_model_free_dynamic_k_capacity_matrix.py
```

结果为 `42 passed`。覆盖 Qwen override、DeepSeek 576-token 自动 budget、完整整数 case 空间、
matrix/child 参数透传，以及 matrix/direct runner 的 TCP 端口上界拒绝。两个脚本
`py_compile` 通过。

双模型 matrix dry-run：

```bash
PYTHONPATH=. /home/linke/miniconda3/envs/nano_moe_refactor/bin/python \
  scripts/run_model_free_dynamic_k_capacity_matrix.py \
  --model-families qwen,deepseek --cache-ratios 0.20 --paired-repeats 2 \
  --qwen-dataset-samples 8 --qwen-dataset-offset 24 \
  --qwen-output-tokens 64 \
  --deepseek-dataset-samples 16 --deepseek-dataset-offset 48 \
  --deepseek-output-tokens 128 \
  --qwen-gpu 2 --deepseek-gpu 1 \
  --qwen-cpus 64-96 --deepseek-cpus 16-23,33-56 \
  --dist-port-base 60000 --dry-run \
  --output-root results/model_free_dynamic_k_optimization_20260907/e137_custom_output_axis_runner_dry_run
```

生成结果：

- Qwen：`fixed_k1..fixed_k9,model_free`、output 64、port base 60000；
- DeepSeek：`fixed_k1..fixed_k6,model_free`、output 128、port base 61000；
- 两边默认开启真实 verify-bucket warmup，使用同一个普通 `model_free` case。

进一步对 DeepSeek child runner 执行 dry-run，确认最终 benchmark command 为
`output_lens=128`、`max_input_tokens=448`、`max_num_batched_tokens=576`、
`max_model_len=576`：

```text
results/model_free_dynamic_k_optimization_20260907/e137_custom_output_axis_runner_dry_run/commands.json
results/model_free_dynamic_k_optimization_20260907/e138_deepseek_output128_runner_dry_run/commands.json
```

## 4. 性能与决策

本节点不改变 runtime 执行路径，因而不产生新的性能主张；提交前最近的干净实测仍是 E134/E136：
Qwen/DeepSeek disjoint slice 相对完整 fixed oracle 的 paired 几何回退为
`+3.793%/+0.256%`，四个单轮 pair 全部通过 5%。

接受该自动化入口用于下一节点的真实 custom-output 矩阵。它允许同一 dynamic-K 算法在模型、
cache ratio 与输出长度变化时直接运行，无需人工 profile 调优；如果未来确需系统校准，也只能
作为共享自动 warmup/在线过程加入，不能生成模型或 workload 专属 length 表。
