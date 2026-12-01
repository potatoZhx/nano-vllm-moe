# MoE-SpAc：省略原生线程参数的独立复测

排队脚本 `scripts/wait_for_baseline.py` 仅在 `/home/linke/deepseek_budget_length_20260919` 的三框架实验全部完成且 audit.json 通过后启动。本目录与首轮共享 GPU 排他锁，推理严格串行。

执行矩阵、模型、提示词、采样、上下文及显存采样协议沿用首轮 MoE-SpAc；每组合再运行一次，重新校准容量，不复用首轮测量。命令显式使用 `taskset -c 32-63`，删除 `-t/-tb/-td/-tbd`，保留各进程实际原生线程日志。其余线程环境变量默认沿用首轮16，详见 metadata/variant.json。

已验证的容量 GGUF 以单文件符号链接只读复用，清单完整保留；需要新容量时在本目录生成并完整核对所有非缓存 tensor。零缓存私有 CPU 兼容库及算术验证证据来自首轮，哈希再次审计。引擎公共 API 和首轮产物不改动。

恢复：确认 GPU1 空闲后运行 `python scripts/run.py`。失败尝试和校准均保留。完成标准为 status.json 的 complete 与 audit.json 的 ok=true；逐请求数据见 per_request.csv/results.json，表格及两轮对照曲线见 REPORT.md。每组一次，不报告重复测量误差。
