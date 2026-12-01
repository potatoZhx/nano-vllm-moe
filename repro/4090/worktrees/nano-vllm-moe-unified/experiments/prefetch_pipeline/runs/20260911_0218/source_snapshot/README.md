# Prefetch pipeline 实验交付

- `prefetch_pipeline.patch`：可在远端 nano-vllm-moe-unified 仓库应用的 additive patch。
- `files/docs/experiments/prefetch_pipeline.md`：完整使用方式、计时口径、数据格式。
- `files/scripts/prefetch_pipeline/run.py`：独立子进程顺序运行 OFF / ON 并收集一轮。
- `files/scripts/prefetch_pipeline/collect.py`：实验内 CUDA Event 钩子，不修改引擎源码。
- `files/scripts/prefetch_pipeline/plot.py`：正式 JSON / 填充 JSON 使用同一绘图入口。
- `demo/pipeline.json`：填充数据；`demo/pipeline_off.png/.pdf/.svg、demo/pipeline_on.png/.pdf/.svg`：对应示例图。

目标仓库：`4090:/home/linke/nano-vllm-moe-unified`。
基准提交：`8cc20c28711fb9bdbc0d3f5ef0d1cd939c5d6c27`。
补丁尚未应用到远端仓库，仅在 `/tmp` 放置测试文件并执行 `git apply --check`。

## 验证记录（2026-09-09）

- Python 编译、运行入口 `--help` 通过。
- 4 个 CPU 测试通过：跨轮传输裁剪、GPU/host 时间原点换算、缺失 round 报错和 schema 校验。
- 4090 实际 CUDA Event smoke 通过：3 轮小型 GPU 运算，正确提取第 2 轮，时间边界合法。
- 远端真实 Qwen auto 配置 OFF/ON 两侧均通过构造校验；原始动态停止配置的冲突已修复。
- demo 经正式 `--input` 路径再次绘图通过；PNG 已人工查看，无遮挡或截断。
- 远端目标仓库 `git apply --check` 通过。

本次未加载完整模型运行 ON/OFF；示例图是填充数据，不能作为实测结论。
首次完整模型运行仍需按文档执行并查看日志（模型/CPU backend 环境沿用原仓库）。

## 排版修订

GPU / PCIe / CPU 三轨，删除 D2H；ON/OFF 独立输出，完整外框，Time 在轴末端。
图内没有子图编号、说明小字或 synthetic 水印；填充数据身份由 JSON 和本文档标明。
CPU 新增主机调用区间采集，范围与 CUDA Graph 限制见使用文档，不代表全部 CPU 专家执行。
