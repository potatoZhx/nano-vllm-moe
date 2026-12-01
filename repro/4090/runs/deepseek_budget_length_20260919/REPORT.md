# DeepSeek-V2-Lite 显存预算与输出长度实验

主指标是有效请求 TPOT 的算术平均；每组合一次，不绘制重复测量误差。OOM 不记为零延迟；OOM 行的显存峰值来自容量下限证据，不能当作80条请求的测量结果。校准和验证结果不纳入正式均值。

|实验|框架|档位|有效数|TPOT ms|实际输出均值|槽位|ratio|峰值 GiB|
|---|---|---:|---:|---:|---:|---:|---:|---:|
|hbm|CACHED|12|80|34.2852|503.0875|364|0.2188|11.7170|
|hbm|CACHED|15|80|27.4392|493.2000|546|0.3281|14.6604|
|hbm|CACHED|18|80|22.8397|509.8000|728|0.4375|17.5706|
|hbm|CACHED|21|80|19.5020|486.4625|910|0.5469|20.5980|
|hbm|KTransformers|12|80|33.4799|415.2500|0|0.0000|3.2288|
|hbm|KTransformers|15|80|33.4799|415.2500|0|0.0000|3.2288|
|hbm|KTransformers|18|80|33.4799|415.2500|0|0.0000|3.2288|
|hbm|KTransformers|21|80|33.4799|415.2500|0|0.0000|3.2288|
|hbm|MoE-SpAc|12|0|OOM|—|0|0|14.2913|
|hbm|MoE-SpAc|15|80|26.0567|432.1750|0|0.0000|14.2952|
|hbm|MoE-SpAc|18|80|20.4479|439.8250|193|0.1160|17.7483|
|hbm|MoE-SpAc|21|80|25.6777|446.7250|256|0.1538|18.7639|
|length|CACHED|1024|4|14.7356|1024|1040|0.6250|23.2874|
|length|CACHED|2048|4|14.8294|2048|1040|0.6250|23.2874|
|length|CACHED|4096|4|15.6670|4096|1040|0.6250|23.2874|
|length|CACHED|8192|4|16.9417|8192|1040|0.6250|23.2874|
|length|KTransformers|1024|4|33.6217|871.2500|0|0.0000|3.2405|
|length|KTransformers|2048|4|33.7900|1639.2500|0|0.0000|3.2795|
|length|KTransformers|4096|4|34.3881|3175.2500|0|0.0000|3.3381|
|length|KTransformers|8192|4|35.3029|6247.2500|0|0.0000|3.4553|
|length|MoE-SpAc|1024|4|27.0884|1030.2500|256|0.1538|18.8499|
|length|MoE-SpAc|2048|4|27.3197|2051.7500|256|0.1538|18.8499|
|length|MoE-SpAc|4096|4|27.9097|4101.5000|256|0.1538|18.8499|
|length|MoE-SpAc|8192|4|28.6194|8196.5000|256|0.1538|18.8499|

绑核审计：CACHED 的 CPUInfer 原生绑定为0–15；KT 的双NUMA线程池原生绑定为0–7及64–71。CACHED实验私有兼容库将绑定约束在32–63；KT按用户2026-09-20指示恢复原生双NUMA放置，不加载绑核兼容库，并检查16线程各占一个不同核心；公共引擎源码不变。此前 CACHED 记录全部移至 rejected_affinity，不纳入结果。所有后续 CACHED/KT 进程在加载后与结束时逐线程校验。

零缓存兼容：MoE-SpAc 原 CPU kernel 把非负 expert IDs 视为 GPU 命中；没有 prefetch tensors 时该行为会漏算专家。因此仅零缓存进程加载实验目录内的 CPU backend 修正，正常缓存仍加载原库。三个测试验证普通零缓存 IDs、原生有符号 miss IDs、原生 hit 跳过逻辑，共288个输出逐值精确匹配参考。补丁与库哈希在 metadata/zero_cache_*，测试见 zero_cache_test.log。

协议差异：CACHED 冻结 45bf1da，BF16、direct-active、K=3–6、三个默认优化；HBM 原 MT-Bench formatter、8192 context、25 KV blocks，temperature=.8/top-k=40/top-p=.95，seed=20260719+i，decode/(N−1)。KT BF16 CPU-experts，HBM raw prompt/context4096/.6/20/.95/seed123，稳定态 TPOT（无 replay 时保留原生 including-capture fallback）；长输出 including-capture，同时保存两种计时。MoE-SpAc F16 target + GPU Q4_K_M drafter（原生28/28层offload），HBM target/drafter context 均8192，draft8/.8/40/.95/min-p.05/seed8，原生 decode/N。

长输出均使用原四条请求的原始内容、context8704、greedy、seed20260719；容量在8192输出档校准后冻结，CACHED固定34 KV blocks。CACHED 环境的 HF Base tokenizer 默认不添加 BOS；KT 环境与 MoE-SpAc 原生添加 BOS 100000，其余输入 IDs 逐条核对一致。保留各自原生 EOS、提前结束及 speculative 尾轮超预算，不补齐或截断。CACHED 保存输出 IDs；KT 原适配器未返回 IDs；MoE-SpAc 原日志未提供输出 IDs/停止原因，明确记为不可取得。

所有任务在 GPU1 串行。CACHED/MoE-SpAc CPU affinity32–63；KT按用户更正要求使用原生双NUMA专家线程放置（0–7及64–71），启动进程其余线程仍继承32–63。CPUInfer及四项MoE-SpAc原生线程参数16。显存每0.5秒采样，涵盖加载、预热和推理，峰值可能漏掉短于采样间隔的瞬态；256MiB余量用于容量选择。DeepSeek ratio=slots/1664，专家每个16.5MiB。KT显存基线只新测80条，满足预算时复用同次结果，CSV中的四档不是四次独立实验。GGUF完整非缓存tensor字节校验记录在models/*.capacity.json；配置、模型/源码哈希在metadata；各尝试的完整日志及显存轨迹保留在calibration、validation、main。

KT 长上下文验证的合成输入超过原生 CPU 专家临时缓冲区的1024 token上限，原始崩溃已保留。仅验证进程将独立的专家计算按1024 token分批提交；全部正式输入低于该上限，仍使用原适配器路径。KT 的8704上下文是输入限制配置，KV按原生 prompt + output budget + 8 分配；原生 EOS 可能令实际输出远短于预算。

CACHED 和 KT 在每组内复用已加载模型；MoE-SpAc 按原生单请求程序逐条启动。加载和单独预热不进入主 TPOT，但计入显存采样。

![HBM budget](hbm_tpot.png)

![Output length](length_tpot.png)

可导出曲线：[HBM PDF](hbm_tpot.pdf)、[HBM SVG](hbm_tpot.svg)、[输出长度 PDF](length_tpot.pdf)、[输出长度 SVG](length_tpot.svg)。

KT更正（2026-09-20）：此前通用affinity映射把两个NUMA池的16个专家线程挤到8核，导致约294ms的异常结果。旧KT数据已移至rejected_kt_affinity_collision_20260920并排除；按用户指示最终更正运行移除绑核兼容库，恢复原生双NUMA放置，逐线程检查16个不同CPU；严格32–63的无冲突映射只作为诊断/已被替代尝试保留，不纳入最终均值。详细对照见[诊断报告](../kt_tpot_diagnosis_20260920/REPORT.md)。

12 GiB不可行仅限本轮固定GPU drafter与8192上下文协议；[3080可运行配置核查](../deepseek_3080_config_check_20260920/REPORT.md)。
