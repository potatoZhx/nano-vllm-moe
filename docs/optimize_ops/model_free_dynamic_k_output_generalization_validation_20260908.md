# Training-Free Dynamic-K：双模型输出长度与显存预留复验（2026-09-08）

## 1. 结论

干净提交 `59b0e68b6880a25ff9002b675a315cee04993b1e` 上的 E141/E142 均通过完整连续
fixed-oracle 5% gate：

| 模型 / workload | dynamic | 聚合 fixed case oracle | 严格 paired oracle delta | 最差单轮 | gate |
|---|---:|---:|---:|---:|---:|
| DeepSeek，16×128 output | 40.595185 | K1，40.945457 | **-0.855459%** | +3.014787% | 2/2 |
| Qwen，8×64 output | 36.670048 | K3，36.917862 | **+1.358741%** | +4.142036% | 2/2 |

两 cell 等权几何 delta 为 **+0.245528%**，远低于允许的 5% fallback；4/4 单轮 pair 全部
通过。DeepSeek 224/224、Qwen 160/160 case-request 有效，共 384/384。E140 的同一
DeepSeek dynamic workload 在 8/16 后 OOM，加入自动 reserve 后两轮均为 16/16，证明修复覆盖
了实际请求路径。

这里“聚合 fixed case oracle”是在两轮聚合后选择同一个 fixed K；更严格的 paired delta 则允许
每轮分别选择当轮最快 K。Qwen 两轮 oracle 为 K3/K5，所以即使 dynamic 的聚合绝对值低于聚合
K3，严格 paired 口径仍报告保守的 +1.359%。本文及 matrix gate 采用后者，不放宽分母。

## 2. 不变的实验合同

两张矩阵在同一提交同时启动，没有 controller 调参：

- cache ratio 都请求 0.20，实际为 0.203125；
- `model_free` 都使用 online acceptance + logits entropy + accuracy-gated route acceptance、
  step-aligned route-conditioned verify cost 和 continuous graph-bucket MPC；
- Qwen 完整扫描 fixed K=1..9，DeepSeek 完整扫描 K=1..6；
- 两轮顺序平衡，奇数轮反向执行；
- 都执行真实 verify graph bucket warmup；
- Qwen 使用 MMLU-Pro offset 24、GPU 2、CPU 64--96；DeepSeek 使用 offset 48、GPU 1、CPU
  16--23,33--56；
- `environment.json` 记录 GPU UUID、CPU/NUMA、revision 与 clean worktree。

实际命令及全部子命令保存在：

```text
results/model_free_dynamic_k_optimization_20260907/
  e141_deepseek_capacity020_output128_reserved_full_oracle_matrix/commands.json
results/model_free_dynamic_k_optimization_20260907/
  e142_qwen_capacity020_output064_reserved_full_oracle_matrix/commands.json
```

## 3. DeepSeek E141

结果：

```text
results/model_free_dynamic_k_optimization_20260907/
  e141_deepseek_capacity020_output128_reserved_full_oracle_matrix/matrix_summary.json
```

两轮 dynamic 为 `39.815565/41.390071 ms/token`，两轮 fixed K1 oracle 为
`41.726776/40.178767`，paired delta 为 `-4.580300%/+3.014787%`。完整 fixed 曲线随 K 增大
总体变慢；两轮 oracle 都是 K1。

启动日志在每次模型重载时稳定报告：

```text
raw_blocks=185 fallback_reserve_mib=16.50 fallback_reserve_blocks=1 blocks=184
```

dynamic 实际正 K 覆盖 1..6，直方图为
`{0:18,1:1583,2:296,3:138,4:39,5:5,6:7}`。在长输出、低 cache 命中成本较高的 workload
中，统一算法自动把多数 step 收缩到 K1，但仍在收益预测成立时使用 K2..K6；没有 DeepSeek
专属 length 表。

组件准确性：

| 组件 | bias | MAE | 说明 |
|---|---:|---:|---|
| selected acceptance | -0.087444 | 0.393844 | 保守而非乐观 |
| base/logits acceptance | -0.063125 | 0.360702 | route 不准时的回退 expert |
| route acceptance | -0.227482 | 0.448963 | 仅 101/705 个 signal action 通过 gate |
| verify warm cost | -2.588091 ms | 6.289356 ms | 1961 个因果样本 |
| base verify route cost | -10.097274 ms | 12.678183 ms | 224 个 step-aligned 样本 |
| route-conditioned cost | -8.005404 ms | 10.539721 ms | MAE 改善 **16.87%** |

route acceptance 在本 workload 较差，在线 gate 自动抑制它；路由信号没有被删除，因为它仍显著
改善 verify cost，并在准确时参与 acceptance。这正是共享算法需要的“保留丰富信号但按在线
准确性退化”的行为。

## 4. Qwen E142

结果：

```text
results/model_free_dynamic_k_optimization_20260907/
  e142_qwen_capacity020_output064_reserved_full_oracle_matrix/matrix_summary.json
```

两轮 dynamic 为 `35.477568/37.902610 ms/token`。严格当轮 fixed oracle 为 K3/K5，分别
`35.963130/36.395112`，paired delta 为 `-1.350167%/+4.142036%`。后一轮接近但仍低于 5%
上限；顺序平衡后的总体 +1.359% 符合允许的泛化 fallback。

每次模型重载稳定报告：

```text
raw_blocks=284 fallback_reserve_mib=9.00 fallback_reserve_blocks=1 blocks=283
```

本次 dynamic 实际正 K 覆盖 1..8，直方图为
`{0:4,1:104,2:56,3:56,4:53,5:17,6:16,7:14,8:4}`，lookahead target 还覆盖 K9。修复前
同 workload 的 E139 实际覆盖 K1..K9；因此选择空间仍是完整连续整数 1..9，E142 未实际落到
K9 是在线成本/接受率结果，不是候选边界。

组件准确性：

| 组件 | bias | MAE | 说明 |
|---|---:|---:|---|
| selected acceptance | -0.072267 | 0.259453 | 保守而非乐观 |
| base/logits acceptance | -0.030664 | 0.251730 | 无 route 或 route gate 失败时使用 |
| route acceptance | -0.070589 | 0.270864 | 102/229 个 signal action 通过 gate |
| verify warm cost | +0.267866 ms | 7.426718 ms | 227 个因果样本 |
| base verify route cost | -12.861321 ms | 15.553663 ms | 135 个 step-aligned 样本 |
| route-conditioned cost | -9.430859 ms | 13.889643 ms | MAE 改善 **10.70%** |

## 5. 泛化判断与后续

接受 `59b0e68` 的运行时 reserve 与原 shared dynamic-K 组合：它用实际 expert shape/dtype 和
KV block 大小自动适应两个模型，在相同系统设置下都接近或优于完整 fixed oracle，且没有为
cache ratio、输出长度、GPU 或服务器新增参数。预留一个 block 没有改变样本合法性，也没有使
任一模型越过 5% fallback。

E139（Q64，无 reserve）与 E142（Q64，有 reserve）都通过，但 paired 几何 delta 从 -1.813%
漂到 +1.359%；这属于已用顺序平衡和 5% 合同吸收的运行方差，不据此添加 Qwen 例外。下一步
优先扩大 output/request-size 组合或在另一服务器/GPU 架构运行同一自动矩阵；如需系统调优，
只允许共享的自动 warmup/在线校准，不生成模型或 cache-ratio 专属 K 表。生产 `auto` 继续保持
现有 fixed 默认，直到跨服务器证据足够。
