# LongBench-Write 单次实验

本目录保存独立适配脚本和结果，三个引擎源码保持不变。

## 配置

- CACHED：冻结于本次开始时的 `auto` 配置，direct-active=all、staging=0。CPU 专家派生开关按现有 benchmark 显式启用。默认平均每层 42 个专家；KV 不足时按实际缺口计算可行 ratio，计算证据保留在失败 attempt 的 `ratio_calculation.json`。
- KTransformers：原有 BF16 CPU-experts 后端；MoE-SpAc：原有 F16/F32 GGUF 目标和 Qwen3-4B-Q8_0 drafter、draft=8。
- GPU 1，进程 CPU affinity=32–63，专家线程=16。CACHED 的 CPUInfer 仍使用其内部 NUMA 绑定；运行日志保留受限外部 affinity 的性能提示。
- greedy，seed=20260719，同一份 Qwen 非思考 chat prompt。预算 8192、1024、2048、4096，各系统每条请求一次，共 48 条。
- 每请求独立进程。CACHED 使用已有 verify-bucket warmup，KT 使用独立 4-token warmup，MoE-SpAc 使用 binary 内置 warmup。没有独立长输出 pilot。

## 运行与恢复

```bash
python3 /home/linke/longbench_write_single_20260915/scripts/run.py --phase smoke
python3 /home/linke/longbench_write_single_20260915/scripts/run.py --phase main
/home/linke/miniconda3/envs/nano_moe/bin/python /home/linke/longbench_write_single_20260915/scripts/report.py
```

执行器用文件锁防止本实验重复启动，结果以 system/budget/request 标识。已成功且 CACHED 槽位配置相同的任务自动跳过；每次尝试保留独立目录。异常时停止供检查，修复独立脚本或完成显存预算分析后使用相同命令恢复。`status.json` 保存当前任务。

## 原生指标限制

各引擎保留原有 EOS、尾轮提交和 KV 分配方式；超出预算的输出不裁剪。CACHED 保存 native step decode/(N−1)，KT 主展示原生 including-capture 指标，MoE-SpAc 保存 native decode/N。三者计时边界不同，不把其比值称为严格统一口径加速比。

不能通过现有接口导出的完整提交 token IDs、首末 token 时间和停止原因记为不可得。MoE-SpAc 的终端输出仅用于文本归档，不作为 token 时间或重新分词计数依据。

初始配置、模型清单、源码哈希、原有 diff、显存理论量位于 `metadata/`；`smoke/` 和 `main/` 包含每次尝试的命令、配置、原生输出、显存采样和结果。
