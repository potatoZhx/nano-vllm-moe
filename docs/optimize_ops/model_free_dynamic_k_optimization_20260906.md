# Training-Free Dynamic-K 持续优化进度（2026-09-06）

## 验收合同

| 模型 | workload | 历史参考 | 2% hard gate |
|---|---|---:|---:|
| Qwen | MMLU-Pro 24×512 | 26.959701 | 27.498895 ms/token |
| DeepSeek | `per_layer_slots` 1×64 | 22.119000 | 22.561380 ms/token |

每个性能节点必须同时包含有效实现、独立节点文档、真实实验路径、测试结果和本进度更新；
生产 README 必须与该节点能力一致。raw results 位于 gitignored `results/`，失败或被修复取代
的 source 移入可恢复回收站。

## 节点进度

| 节点 | 状态 | TPOT | 文档 | 生产默认 |
|---|---|---:|---|---|
| Qwen analytic entropy/route K6/9 | gate 通过 | 26.295574 | `model_free_dynamic_k_qwen_20260906.md` | 保持 fixed K6 |
| DeepSeek training-free dynamic K | 实施中 | — | — | 保持 fixed K4 |

## 当前结论

Qwen 已用 sampler entropy reuse、route anomaly guard、在线 latency EWMA 和精确 K6/K9 graph
boundary 替代离线 predictor。相对当前主线 TPOT -1.153%，相对 branch fixed K6 +0.785%，
因此作为 opt-in profile 提交。

下一节点继续 DeepSeek，并在其提交中补充独立文档、gate、README 和本表。
