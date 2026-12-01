# DeepSeek 显存预算与输出长度实验

独立实验目录；CACHED 在 `cached-source/` 中冻结到 `45bf1da`。不修改原 Qwen 结果或引擎公共 API。

运行与恢复：

```bash
python scripts/run.py > main-resume.log 2>&1
```

准备脚本使用 `nano_moe_refactor` Python；运行器自动选择三个框架的环境。绘图使用已有 matplotlib 的 `ktransformers` Python。`runner.lock` 防止本实验重复启动，启动前确认 GPU 1 空闲。校准、验证与正式任务串行。

结果位于 `results.json`、`per_request.csv`、`summary.json`、`summary.csv`、`REPORT.md` 和 `hbm_tpot.*` / `length_tpot.*`。运行过程中这些文件是已完成组的阶段性汇总，只有 `status.json` 的 `state=complete` 且 `audit.json` 的 `ok=true` 才表示整个矩阵完成。

`accepted/` 指向每个有效正式组的完整目录。中断组整组重测并保留旧目录；超预算尝试保留在 `main/` 并写 `rejected.json`，不混入有效结果。OOM 有独立分类和证据，其他错误不冒充 OOM。正式组保存逐条原始指标、输出（CACHED/KT 文本与 MoE-SpAc 原生完整日志）、实际配置、输入 IDs、0.5 秒显存轨迹与实际缓存容量。KT 的 HBM 80 条只测一次，摘要中供满足预算的档位共用，逐请求文件不复制四份。

MoE-SpAc 正容量使用独立 GGUF，只调整三个 prefetch tensors；原生 CUDA kernel 的 CPU-miss ID 路径要求正容量至少 64 槽位。1 槽位预检的断言证据保留在 `validation/MoE-SpAc/short/`，属于不合法容量，不是 CUDA OOM。零缓存通过省略引擎本来允许缺省的三个 prefetch tensors 表达；仍完整比较所有非缓存权重字节。缓存 ratio 始终为 slots/1664。

重新生成汇总与审计：

```bash
/home/linke/miniconda3/envs/ktransformers/bin/python scripts/report.py
python scripts/audit.py
```

零缓存模式还使用私有 CPU backend 兼容补丁：原内核把非负 IDs 当作 GPU 命中，省略缓存时必须恢复普通 CPU 专家计算。仅 `slots=0` 子进程设置 `MOE_SPAC_ZERO_CACHE=1` 并加载 `zero-cache-lib/libggml-cpu.so`，其他二进制和 CUDA 库均来自原 DeepSeek 构建。`scripts/build_zero_cache.py` 可重建，`scripts/test_zero_cache.cpp` 对三种路由模式共 288 个输出进行了精确参考验证。

严格绑核：`affinity_guard.so` 拦截 CPUInfer 的 hwloc 绑定，把其原生 0–15 单核绑定映射到32–47；其他线程保留32–63。只由实验启动环境加载，不修改共享库。真实 `kt_kernel.CPUInfer` 的16线程检查见 `cpuinfer_affinity_test.log`。早期不符合线程约束的 CACHED 测量保留于 `rejected_affinity/`，不纳入正式结果。

首次在新目录复现时，先创建冻结工作树，再构建私有兼容库、准备输入。已有本目录产物可直接恢复，不要在运行中重新覆盖 metadata：

```bash
gcc -shared -fPIC -O2 scripts/affinity_guard.c -lhwloc -ldl -o affinity_guard.so
python scripts/build_zero_cache.py
CUDA_VISIBLE_DEVICES=1 /home/linke/miniconda3/envs/nano_moe_refactor/bin/python scripts/prepare.py
python scripts/run.py
```

长上下文验证优先审核8192输出校准中真实达到8192以上总序列长度的记录，并在 `validation/*/long_context/validation.json` 显式记录引用；这不是额外的一次计时测量。所有校准记录仍排除在正式统计之外。


2026-09-20 KT更正：用户明确要求恢复原生线程放置。KT不加载任何LD_PRELOAD绑核兼容库，16个专家线程原生绑定NUMA0的0–7及NUMA1的64–71；启动进程其余线程继承32–63。旧冲突映射数据及严格32–63中间尝试分目录保留并排除，正式KT请求整组重跑。详见metadata/kt_native_placement_override.json及../kt_tpot_diagnosis_20260920/REPORT.md。
