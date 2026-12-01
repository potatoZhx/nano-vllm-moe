# DeepSeek-V2-Lite 显存预算与输出长度实验

主指标是有效请求 TPOT 的算术平均；每组合一次，不绘制重复测量误差。OOM 不记为零延迟；OOM 行的显存峰值来自容量下限证据，不能当作80条请求的测量结果。校准和验证结果不纳入正式均值。

|实验|框架|档位|有效数|TPOT ms|实际输出均值|槽位|ratio|峰值 GiB|
|---|---|---:|---:|---:|---:|---:|---:|---:|
|hbm|MoE-SpAc|12|0|OOM|—|0|0|14.2913|
|hbm|MoE-SpAc|15|80|32.0878|432.1750|0|0.0000|14.2952|
|hbm|MoE-SpAc|18|80|25.2272|439.5125|193|0.1160|17.7483|
|hbm|MoE-SpAc|21|80|31.5225|445.1875|256|0.1538|18.7639|
|length|MoE-SpAc|1024|4|33.6630|1028.5000|256|0.1538|18.8519|
|length|MoE-SpAc|2048|4|33.2236|2052.2500|256|0.1538|18.8519|
|length|MoE-SpAc|4096|4|33.6008|4102|256|0.1538|18.8519|
|length|MoE-SpAc|8192|4|34.2770|8197|256|0.1538|18.8499|

这是首轮全部完成后的独立复测。MoE-SpAc 的四项原生线程参数 -t/-tb/-td/-tbd 均省略，使用 taskset -c 32-63 限制 CPU affinity；使用原二进制的同一已编译libcommon.a解析器单独核验默认线程数，见metadata/native_thread_defaults.json；进程线程快照和原生日志保存在逐请求目录。环境变量配置见 metadata/variant.json 和每组 environment.json。容量在本目录重新校准，首轮校准数据不混入本轮。曲线虚线为首轮显式16线程结果。

HBM：80条MT-Bench首轮原文、512输出预算，target/drafter context均8192；temperature=.8/top-k=40/top-p=.95/min-p=.05/seed8。长输出：原始4条LongBench-Write请求，1024/2048/4096/8192预算、context8704、greedy、seed20260719，容量在8192档校准后冻结。保留原生EOS、提前结束和尾轮超预算，不补齐或裁剪。

F16 target、GPU Q4_K_M drafter、draft8；每专家16.5MiB，ratio=slots/1664，容量上限256，预留256MiB。零缓存仍使用首轮验证的私有CPU兼容库；正常缓存使用原库。独立GGUF复用已完整校验的只读文件，新增容量文件在本目录构建并全量核对非缓存tensor字节。

主指标逐请求原生decode/N的算术平均，单次实验无重复测量误差。显存每0.5秒采样加载、预热和推理；OOM不记为零延迟。token IDs及明确停止原因原生不可取得，已标注；原始日志完整保存。每请求独立原生进程，GPU1串行运行。配置、源码/模型哈希、校准及OOM证据均保留。

![HBM](hbm_tpot.png)

![Length](length_tpot.png)

[HBM PDF](hbm_tpot.pdf) / [HBM SVG](hbm_tpot.svg) / [Length PDF](length_tpot.pdf) / [Length SVG](length_tpot.svg)


配置范围澄清（2026-09-20）：本报告的12 GiB预算不可行仅限于Q4_K_M drafter全GPU、target/drafter均8192上下文且只调整target专家缓存的协议。3080已有Q4_0 drafter部分CPU、4096上下文的成功记录。详见[3080配置核查](../deepseek_3080_config_check_20260920/REPORT.md)。
