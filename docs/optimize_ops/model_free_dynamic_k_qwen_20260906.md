# Qwen Training-Free Dynamic-K 节点（2026-09-06）

状态：有效，性能 gate 通过

对应 commit：`feat(spec): validate training-free dynamic-k for Qwen`

## 目标

为 Qwen3-30B-A3B 去掉 dynamic K 对离线 acceptance predictor 和 verify-cost model 的依赖，
同时不劣于 `docs/unified_mainline_plan.md` 的 27.498895 ms/token hard gate。

## 实现

- `B(q)=clamp(1-sqrt(0.2*H(q)),0,1)` 使用 sampler 实际 distribution 的全词表 entropy；
- greedy 使用 temperature=1 raw distribution；standard sampling 包含 temperature/top-k/top-p；
- sampler 一次返回 token 与 entropy，不重算 full-vocabulary softmax；
- route overlap 只在低于 0.5 时作为异常保护，避免重复惩罚常规 reroute；
- 只在精确 verify graph 边界 K6 比较是否继续到 K9；预计改善不足 0.5 ms/token 时停止；
- draft/verify cost 来自进程内 EWMA，不加载任何 checkpoint；K7--9 跳过 predictor tail/readback。

profile 为 `configs/experiments/model_free_dynamic_k.toml`，benchmark preset 为
`k9_model_free_boundary`。

## 实验与结果

根路径：

```text
results/model_free_dynamic_k_optimization_20260906/
```

| ID | workload | TPOT ms/token | 结论 / raw path |
|---|---|---:|---|
| E00 | 24×512 fixed K6 | 26.090690 | branch control；`e00_fixed_k6/` |
| E01 | 4×128 initial screen | 27.057708 | pred 0.8970 / observed 0.9404；`e01_screen_model_free/` |
| E02 | 4×128 fixed K6 | 28.003384 | screen control；`e02_screen_fixed_k6/` |
| E03 | 24×512 initial gate | 26.332967 | 通过 hard gate；`e03_gate_model_free/` |
| E04 | recent-window-only | 29.672326 | 被最终 controller 取代并移入回收站 |
| E05 | entropy-only | 28.361585 | 被 route anomaly guard 取代并移入回收站 |
| E06 | 4×128 final screen | 26.373635 | 相对 E02 -5.82%；`e06_screen_margin050/` |
| E07 | 24×512 final gate | 26.295574 | 24/24 valid；`e07_gate_margin050/` |

E07 p50/p90 为 26.314137/27.780897。相对 E00 为 +0.785%，但相对当前主线
26.602455 为 -1.153%，比 hard gate 低 4.376%。E06 prediction/observed mean 为
0.898738/0.949622，bias -0.050884；74 次边界决策 continue 20 / stop 54，K histogram
`{0:1,3:1,4:1,5:1,6:54,9:20}`。

正式复现：

```bash
/home/linke/miniconda3/envs/nano_moe_refactor/bin/python \
  scripts/run_model_free_dynamic_k_optimization.py \
  --model-family qwen --phase gate --cases model_free \
  --gpu 2 --cpus 64-96 --dist-port-base 42720 \
  --baseline-summary \
  results/model_free_dynamic_k_optimization_20260906/e00_fixed_k6/summary.json \
  --output-root \
  results/model_free_dynamic_k_optimization_20260906/e07_gate_margin050
```

## 验证与决策

定向 suite、Qwen dry-run、`compileall` 和 `git diff --check` 均通过。最终双模型扩展前的完整
回归在总进度文档持续记录。

本节点接受 Qwen training-free K6/9 为 opt-in profile。由于 branch fixed K6 仍快 0.785%，
不修改生产 `auto`。
