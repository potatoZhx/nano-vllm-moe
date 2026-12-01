# MoE-SpAc 24 GiB 原生16线程对照实验

80条MT-Bench首轮请求各跑一次；对照基线为2026-09-17的自动线程运行，本轮仅新增显式16线程运行。CACHED、KTransformers及其他显存档位未重跑。
启动命令逐请求验证：唯一变化为增加 -t 16 -tb 16 -td 16 -tbd 16。模型文件、二进制、1106缓存槽位、输入、seed=8、temperature=0.8、top-k=40、top-p=0.95、min-p=0.05、原生采样顺序、context=4096、draft=8、原生停止和512-token预算均保留。
GPU1，CPU affinity32–63，OMP/MKL/OPENBLAS/NUMEXPR线程环境变量均16。使用同一构建的参数探针验证四组原生参数均16，显式OpenMP团队大小16；历史自动配置探针重现为128。
两组均为逐请求原生 decode_seconds/decoded_tokens 的算术平均。GPU峰值按NVML每0.5秒采样，包含加载和warmup。

| 配置 | 请求数 | 平均 TPOT ms/token | 峰值 GiB | 平均输出tokens | 平均接受率 |
|---|---:|---:|---:|---:|---:|
| native_auto_128_baseline | 80 | 51.663 | 19.116 | 513.600 | 53.467% |
| explicit_native_16 | 80 | 33.158 | 19.116 | 513.837 | 53.020% |

请求平均TPOT降低 **35.82%**，速度比 **1.558×**；80/80条请求TPOT降低；23/80条输出文本完全一致。

这是与历史基线的单次对照，未用重复试验估计时间波动；原生线程数可能影响浮点运算顺序及随机采样输出，逐请求输出长度与接受率另行记录。

完整性检查：0个问题。逐请求对比见paired_results.csv，参数探针见metadata/thread_parameter_probe.json。
