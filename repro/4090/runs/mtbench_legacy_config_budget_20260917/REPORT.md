# MT-Bench 旧工作负载配置与五档缓存容量实验

已记录 800/800 条正式结果。

每个系统每档80条首轮请求，单次运行；KTransformers 未重跑，复用2026-09-16旧三数据集MT-Bench基线。
CACHED 使用冻结的最新 auto 算法，direct-active=all、staging=0；User:/Assistant: 提示词，temperature=0.8、top-k=40、top-p=0.95，seed=20260719+原始索引，max_model_len=8192、25个KV blocks。
MoE-SpAc 使用旧题目原文、escape、seed=8、context=4096、draft=8及原生线程参数；原生temperature=0.8、top-k=40、top-p=0.95、min-p=0.05。两引擎min-p支持和采样顺序不同，未声称完全统一采样。
两者均保留原生EOS判断和512-token预算处理；没有修改引擎停止或采样源码。CACHED保留原生可能的轮内EOS后续写，MoE-SpAc保留输出预算尾部。
主指标是逐请求原生TPOT的算术平均；CACHED为decode/(N−1)，MoE-SpAc为decode/N。N≤1且无有效TPOT时单独记录，不记成0。
24 GiB基准：CACHED 2016槽位（32.8125%），MoE-SpAc 1106槽位（18.0013%）；其他档按扣除实测固定开销和256 MiB余量后的预算比例缩放。ratio分母6144，每expert 9 MiB。
两系统的相同档位是相同预算上限，并不要求实际显存相等。GPU1 NVML每0.5秒采样，峰值包含加载和warmup；不能保证捕获所有瞬时尖峰。
单GPU串行；CPU affinity 32–63，线程环境16。CACHED每档复用引擎，MoE-SpAc每请求独立原生进程。CACHED BF16，MoE-SpAc原目标F16/F32和Q8_0 drafter。
相对旧三数据集，主动改变了CACHED算法、共同采样参数及停止设置，MoE-SpAc容量基准改为18%；此系列并非原三数据集的逐项复刻。

| 系统 | 预算 GiB | 完成请求 | 平均 TPOT ms/token | 实际 ratio | 槽位 | 峰值 GiB |
|---|---:|---:|---:|---:|---:|---:|
| CACHED | 12 | 80/80 | 47.184 | 9.37500% | 576 | 11.133 |
| CACHED | 15 | 80/80 | 36.819 | 14.84375% | 912 | 14.073 |
| CACHED | 18 | 80/80 | 30.430 | 21.09375% | 1296 | 17.615 |
| CACHED | 21 | 80/80 | 26.036 | 26.56250% | 1632 | 20.573 |
| CACHED | 24 | 80/80 | 23.116 | 32.81250% | 2016 | 23.422 |
| MoE-SpAc | 12 | 80/80 | 54.509 | 2.94596% | 181 | 10.985 |
| MoE-SpAc | 15 | 80/80 | 56.372 | 6.70573% | 412 | 13.016 |
| MoE-SpAc | 18 | 80/80 | 52.875 | 10.46549% | 643 | 15.045 |
| MoE-SpAc | 21 | 80/80 | 53.633 | 14.22526% | 874 | 17.076 |
| MoE-SpAc | 24 | 80/80 | 51.663 | 18.00130% | 1106 | 19.116 |

KTransformers旧原生基线（未重跑）：**50.447 ms/token**，原chat/sampling配置，详见metadata/kt_reused_run_config.json。

配置冻结、容量推算与校准位于metadata/和calibration/；逐请求输出、原生日志及计时位于main/。

## 完成与结果解读

2026-09-17 19:32 UTC 完成正式测试，800/800 条记录，完整性检查0个问题。原始模型/引擎源码完整，MoE-SpAc运行二进制SHA-256复核一致。
容量校准阶段发现CACHED若干初始候选超过预算或余量不足，按最大实测非缓存开销重新计算并验证；正式阶段没有OOM或超预算，正式配置全程不变。
CACHED从12到24 GiB档的请求平均TPOT降低51.01%；MoE-SpAc降低5.22%。MoE-SpAc五档TPOT并非单调下降，各档仅测一次，不能从现有结果给较小差异作显著性或单因素因果判断。
本轮24 GiB档实际峰值分别为CACHED 23.422 GiB、MoE-SpAc 19.116 GiB；标称预算相同并不表示实际显存相等。
两引擎共同temperature/top-k/top-p=0.8/40/0.95，但提示词、min-p、采样顺序、原生计时及停止语义仍有差异；KTransformers为原三数据集旧配置基线。
本轮使用现成MoE-SpAc Python环境生成图表，解决CACHED Python环境缺少matplotlib的问题；未改动推理环境依赖或引擎源码。

## 结果文件

- [汇总CSV](summary.csv)
- [逐请求CSV](per_request.csv)
- [完整性检查](audit.json)
- [按预算绘制的曲线](tpot_by_budget.png)
- [按实际显存绘制的曲线](tpot_by_actual_memory.png)
- 同名SVG、PDF可用于导出。

## 2026-09-18 原生线程配置更正

本轮MoE-SpAc未显式设置原生计算线程数。相同构建和保存命令的参数探针重现为target/batch/draft/draft-batch均128；OMP_NUM_THREADS=16没有将显式OpenMP团队限制为16。因而本轮属于原生自动线程配置，不能作为统一16原生线程的对照。详见[线程核对报告](thread_diagnosis/REPORT.md)。原始结果保持不变。
