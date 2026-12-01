# DeepSeek CACHED 固定 K / 动态 K 绑核检查

固定 K 计划：MT-Bench 原序前40条（81–120），输出预算256，K=1/2/3/4/6/8，预算12/15/18/21/24 GiB，每组独立进程、每请求单次。源码独立 worktree 固定45bf1da；原生EOS、采样与尾轮行为保留。主指标为有效请求 decode/(N−1) 算术平均。

`metadata/` 保存模型及源码哈希、原始auto配置、请求和容量冻结记录。`validation/` 是独立短请求验证。所有worker均显式预热verify buckets 2–10（3次/桶），计时前恢复相应K策略，KV限制只在worker内置为25 blocks。

根据用户后续指示，先完成了独立绑核对照，再恢复固定K扫描。对照入口为 `scripts/affinity_compare.py`：24 GiB、动态K原始auto策略、CPUInfer16线程，比较32–63绑核与不额外设定进程affinity/不加载绑核interposer（保留CPUInfer原生放置）。比较结果完全隔离在 `affinity_dynamic_24g/`。

运行环境：`/home/linke/miniconda3/envs/nano_moe_refactor/bin/python`。扫描入口 `scripts/run.py`；报告入口 `scripts/report.py`。正式完整组可恢复；未完成组归档后整组重跑。超准入线/实际OOM后降低共同容量并重跑该档所有K。原始和失败证据不覆盖。
