# Qwen Dynamic K + adaptive cache-update budget

集成分支：`integration/dynamic-k-adaptive-budget-20260913`。
工作目录：`/home/linke/nano-vllm-moe-dynamic-k-adaptive`。

组合配置为 `qwen_dynamic_k_cache_update_adaptive_budget`：

```python
from nanovllm import LLM

llm = LLM(
    "/data1/models/Qwen3-30B-A3B",
    config="qwen_dynamic_k_cache_update_adaptive_budget",
)
```

## 版本与组合方式

`nano-vllm-moe-unified` 的最新 Dynamic K 为 `81c4590`，自适应预算为
`5da92a9`。前者已经是后者的祖先，因此从 `5da92a9` 创建新分支即包含两条工作线；
本次通过独立配置明确选择两项算法，无须重复 cherry-pick。

Dynamic K 保留 `online_guarded + depth_safe_hedge` 的 acceptance 估计、
`joint_work` 的在线 route/reroute 成本模型，以及连续 K=1..9、verify bucket=2..10
的 TPOT 决策。`model_free_controller.py`、`model_free_acceptance.py`、
`acceptance_predictor.py`、`cost_proxy.py` 与 `81c4590` 逐字节一致。

cache update 保留增量候选排序、packed transfer、segment 设备边界 fence、warmup
成本校准和在线 verify 完成反馈。draft 上限为 3、窗口比例为 0.45；verify 上限为
32、窗口比例为 0.8；inflight 上限为 48。每个 bucket/segment 独立更新传输成本和预算。

新配置的全部有效字段与当前 `qwen_cache_update_adaptive_budget` 相等：原配置的
`base="auto"` 实际上已继承最新 Dynamic K。新入口明确固定算法选择，避免将历史
固定 K=4 的测量覆盖参数误当成运行时默认配置。解析和代码来源检查保存在
[integration_validation.json](integration_validation.json)。

## 性能验收

验收使用同一台 RTX 4090 GPU2、CPU affinity 64–96、KT 16 threads、batch=1、
同一 38-token prompt、64-token 输出、temperature=0、seed=42、共同 KV 上限 25。
KV 上限只用于对齐历史测量，产品配置不设置该限制。

按固定 K=4 + 自适应预算 → Dynamic K + 自适应预算 → Dynamic K + 自适应预算
→ 固定 K=4 + 自适应预算顺序运行四个独立进程，每进程六个请求。固定 K 对照沿用
已验证实验的 controller 关闭参数；组合组不覆盖 Dynamic K 字段。TPOT 定义为
`decode_sec / (generated_output_tokens - 1)`，排除 prefill、加载和自动 warmup，
不启用 profiler。记录首次请求和重复请求，检查实际 chosen K、完整输出长度、
接受 token 数重建，以及生成后的 resident 权重采样。

| 配置 | 请求数 | 平均 TPOT ms | 首次请求均值 ms | 重复请求均值 ms | 最慢请求 ms |
|---|---:|---:|---:|---:|---:|
| 固定 K=4 + 自适应预算 | 12 | 21.242 | 21.677 | 21.156 | 23.094 |
| Dynamic K + 自适应预算 | 12 | 22.115 | 22.731 | 21.992 | 23.855 |

组合组全部 12 个请求均低于 25 ms，通过用户给定的约 21–25 ms 性能范围要求。
同时，相对本轮固定 K=4 对照，组合组平均慢 **4.11%**，因此没有通过额外记录的
严格同轮均值不劣化检查，也不能宣称优于固定 K=4。两项判断分别保存在
[summary.json](summary.json)，不将达到 25 ms 上限表述为相对所有对照不劣化。
本次没有修改 Dynamic K controller 或通过限制可选 K 来追逐固定 K 对照。

实际生成轮次的 K 分布为 K0/K1/K2/K3/K4/K5 = 2/6/42/94/52/9；K0 是仅剩最后一个
输出 token 的尾部轮次，K1 中也包含输出预算裁剪，不能视为完整 controller 的独立
性能结论。配置仍允许完整 K1..9，warmup 确实执行了 bucket2..10，每 bucket 两个
排除首次后的成本样本。两个组合进程的自动校准耗时分别为 9.17/9.33 秒，取得
28/27 个 route-cost model 观测；生成期间共消费 810 个在线 verify 预算反馈。
203 个实际 draft/verify 轮次记录了 `active + joint_work` 成本路径。

四个进程的 24 个请求均生成完整 64-token 输出，接受 token 数重建通过。每个进程
在计时结束后检查 48 层全部 resident slots 的 126,720 个固定位置权重值，全部与
CPU 原权重匹配，pending transfers 和 feedback 均为 0。这是运行和采样检查，
不代替多任务质量评测或逐 token 跨模式等价验证。

[requests.csv](requests.csv) 保存全部请求 TPOT 和 chosen K；原始逐请求数据、
配置及成本状态保存在本地 `abba_r1/*/result.json`。
[source_hashes.json](source_hashes.json) 的全部生产源码和配置哈希在四次运行前后
均一致。原始运行目录保留在本地，配置、脚本、结果汇总及验证记录随集成提交保存。
当前性能结论仅覆盖上述单提示词和短输出，不保证其他负载同样低于 25 ms。

## 复现

在工作目录中使用安装了模型运行依赖的 Python：

```bash
python experiments/prefetch_pipeline/dynamic_k_adaptive_budget_20260913/run.py \
  --output experiments/prefetch_pipeline/dynamic_k_adaptive_budget_20260913/recheck \
  --requests 6 --gpu 2 --cpu-affinity 64-96
```

输出目录必须不存在；脚本在每个独立进程启动前检查目标 GPU 是否空闲，保存命令、
生产源码和配置哈希，并通过包路径断言确保加载当前 worktree。

CPU 回归覆盖 Dynamic K controller/acceptance、TPOT 停止、warmup、adaptive admission、
segment 边界及配置解析，结果为 **139 passed、24 skipped、20 subtests passed**。
随后在空闲 GPU2 上执行相关 CUDA 测试，**55 passed**，覆盖真实设备反馈、
旧/新权重读者顺序、Dynamic K acceptance 和 TPOT 停止。测试文件及结果记录在
[integration_validation.json](integration_validation.json)。
