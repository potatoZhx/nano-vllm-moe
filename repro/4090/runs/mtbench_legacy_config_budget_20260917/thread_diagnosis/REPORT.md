# MoE-SpAc 原生线程数核对（2026-09-18）

本轮保存的启动命令没有 -t/-tb/-td/-tbd；设置了 OMP/MKL/OPENBLAS/NUMEXPR_NUM_THREADS=16 和进程CPU affinity 32–63。环境变量不等同于MoE-SpAc原生计算线程数。

使用本轮独立构建的 libcommon.a 和同组运行库，编译仅解析参数并创建OpenMP测试团队的探针；没有加载模型或重新测量TPOT。复用本轮请求81命令、CPU affinity和线程环境变量，得到：

| 设置 | target | target batch | draft | draft batch | OMP默认值 | 显式OpenMP团队 |
|---|---:|---:|---:|---:|---:|---:|
| 本轮原命令 | 128 | 128 | 128 | 128 | 16 | 128 |
| 加 -t 16 -tb 16 -td 16 -tbd 16 | 16 | 16 | 16 | 16 | 16 | 16 |

机制：参数解析缺省调用 cpu_get_num_math()；本机非混合架构AMD EPYC路径枚举全机物理核心，得到128，不依据taskset允许的32个CPU缩小。batch/draft参数继承该值。GGML构建启用OpenMP，计算路径使用 parallel num_threads(n_threads)，因此显式请求128，覆盖OMP_NUM_THREADS=16的默认团队大小。

历史正式进程已结束且日志没有记录实际线程池大小；128是使用相同构建、保存命令、CPU拓扑及已知环境设置的重现结果，不是对历史进程/proc的现场采样。探针结果保存于results.json。

这与此前显存预算/不限预算实验显式指定四组16线程的配置不同。128个原生计算线程被限制在32个CPU上可能造成调度与同步开销；目前未做性能控制实验，不能量化它对TPOT差异的贡献。

本轮数据应标为原生自动线程配置，不能作为与CACHED统一16原生计算线程的对照。原完整性审计只确认执行结果与已冻结配置一致，并未验证跨系统原生线程数相等。

修正实验应保持输入、采样、停止、cache容量和CPU affinity等其他设置，给MoE-SpAc命令增加 -t 16 -tb 16 -td 16 -tbd 16，启动前验证实际解析值。原结果保留，不覆盖；CACHED无需因这一问题重跑。该修正不需要改引擎源码。

源码依据：common/common.cpp 的 cpu_get_num_math/postprocess_cpu_params；common/arg.cpp 的参数继承；ggml/src/ggml-cpu/ggml-cpu.c 的显式OpenMP num_threads分支。
