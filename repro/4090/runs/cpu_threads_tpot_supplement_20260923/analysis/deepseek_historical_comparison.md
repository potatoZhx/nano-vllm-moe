# DeepSeek 16线程：14.140 与 16.799 ms 的配置差异

两个数字均为80条完整MT-Bench结果，不是烟测与正式结果混比。原线程实验采用auto及采样协议，未复用最近三数据集实验的冻结配置；因此不能把2.659 ms（18.81%）差异当成同配置性能退化。

|项目|三数据集历史结果|原线程实验|
|---|---|---|
|TPOT算术均值|14.140|16.799|
|Draft rerouting|严格drop_miss|round_robin|
|总slots|1092|1092|
|逐层分配|profile_weighted，38–48|uniform，每层42|
|采样|greedy，temperature0|temperature .8 / top-k40 / top-p .95|
|EOS|忽略，固定512|原生停止，最多512|
|seed|42+i|20260719+i|
|输入tokens|使用冻结tokens，保留原生BOS|原benchmark prepare_prompt_tokens|
|context / KV blocks|4096 / 25|8192 / 29|
|BLAS/OpenMP|1|16|
|CPU放置|进程CPU0–63，NUMA0内存，KT NUMA0|无外层绑核，原生KT placement|
|预热|启动校准后greedy32 tokens|启动校准后原benchmark桶预热|

推理与配置源码167个文件的冻结哈希匹配；配置/调用方式存在上述差异。两边专家工作线程都为16，都是GPU1。

## 现有trace解释的耗时差异

下表按总decode时间/总输出间隔拆分（pooled），用于加法对齐；原线程实验算术均值16.799，pooled为16.792。verify项包含接受处理与异步计算等待，不是纯CPU kernel时间。

|项目|历史|原线程实验|
|---|---:|---:|
|TPOT pooled (ms/token)|14.140019|16.791553|
|draft阶段 (ms/token)|7.823560|9.253808|
|verify/接受阶段 (ms/token)|6.278971|7.479633|
|其余 (ms/token)|0.037488|0.058112|
|平均K|3.757701|3.676718|
|接受率|0.918052|0.888556|
|单轮verify/接受 (ms)|27.939952|31.915355|
|平均输出tokens|512.000000|508.662500|

两阶段均变慢，接受率从91.81%降至88.86%。现有数据不能隔离采样、rerouting、分层容量、CPU资源设置各自的因果贡献。补测会恢复历史完整协议，并只改变KT专家线程数；旧auto曲线和新历史配置曲线分别呈现。

[完整数值及配置差异](deepseek_historical_comparison.json)
