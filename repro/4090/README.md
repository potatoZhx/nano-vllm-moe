# 4090 上的 MoD-SD 实验归档

分支根目录以服务器上的 nano-vllm-moe-dynamic-k-adaptive 为基准，包含该检出的跟踪文件改动。worktrees/ 保留其他检出的源码、实验入口以及能追溯的配置。baselines/ 记录基线仓库的提交、补丁和本地脚本，runs/ 按服务器目录保留 19 组实验资料。server-snapshot.json 记录来源和归档范围，environments.json 记录取样时能读取的解释器与关键包版本。

## 查找和运行实验

    python3 repro/4090/reproduce.py list
    python3 repro/4090/reproduce.py verify
    python3 repro/4090/reproduce.py plan cpu_threads_tpot_20260922 --step smoke

每个实验目录的 README、REPORT、recipes.json 条目以及 metadata/ 提供运行入口、配置和参考结果。benchmark_outputs 下按原运行目录查看各自的命令及数据。部分目录记录诊断或历史对照，入口可能分散在其 README 与子目录中。

在准备好的 4090 工作区运行原驱动，例如：

    python3 repro/4090/reproduce.py run cpu_threads_tpot_20260922 --step smoke --workspace /home/linke

用 --python 指定驱动解释器。驱动启动的子进程仍会按归档脚本选用各基线的解释器。运行前查阅该实验的 prepare、audit 或 report 步骤。补测需要先生成协议所引用的前序实验结果，例如 CPU TPOT 补测会校验基础实验的记录。

## 重建条件

- 按 server-snapshot.json 的提交准备工作区，应用对应的补丁并还原本地脚本。有实验目录自己的 source 或 sources 快照时，以该实验记录的快照和哈希为准。
- 原脚本使用 /home/linke 下的环境、检出和实验路径，以及 /data1/models 下的权重和其他记录在配置里的数据。不同机器上可以用挂载对齐绝对路径。用记录的模型与数据哈希校验输入。
- 历史驱动一般支持续跑，会跳过已有的 complete.json。要重新测量，将运行目录放在独立的工作区，从干净的输出开始，并按原脚本准备输入或校准数据。
- 对比 summary、audit 和已有的逐组统计。TPOT、显存容量和线程亲和性依赖 GPU、CUDA、CPU 拓扑与实际调度环境。
- 此归档包含代码、脚本、配置及通过内容检查的实验参考记录。模型权重、二进制构建产物和含原始请求或回答文本的记录通过原实验记录的路径或校验和恢复。

## 离线复算

    python3 repro/4090/check_tpot.py

该命令按原报告的分组方式，从逐请求 CSV 重新计算平均 TPOT，并逐组对比 summary.csv。它覆盖 8 组实验目录，共 113 个统计分组，无需 GPU 或模型权重。
