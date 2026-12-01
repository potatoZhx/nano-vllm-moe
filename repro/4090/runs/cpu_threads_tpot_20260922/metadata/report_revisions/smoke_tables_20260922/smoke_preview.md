## 烟测结果（预览）

已完成 30/30 组、60/60 条烟测请求。每组仅测 MT-Bench 请求81和133各一次，输出预算64 tokens。表中为两条请求原生TPOT的算术平均，单位 **ms/token，越低越快**。

nano = nano-vllm-moe-dynamic-k-adaptive；KT = KTransformers sosp25-ae。框架各自的历史输入、采样与计时口径见下文。

**烟测数据不计入正式均值。** 样本仅2条，不能据此判断稳定排名、统计显著性或线程扩展的单调性。MoE-SpAc烟测启用了OpenMP团队观察器，正式测量会移除；因此这些烟测TPOT也不能直接替代正式性能结果。

### Qwen3-30B-A3B

|CPU计算线程|nano TPOT|KT TPOT|MoE-SpAc TPOT|
|---:|---:|---:|---:|
|4|32.663|90.940|74.107|
|8|36.909|58.394|48.284|
|16|27.580|49.408|39.533|
|32|23.723|33.448|37.547|
|64|26.312|24.515|37.293|

实际生成 tokens：nano 64；KT 64；MoE-SpAc 68–69。保留原生EOS及投机解码尾轮。

### DeepSeek-V2-Lite

|CPU计算线程|nano TPOT|KT TPOT|MoE-SpAc TPOT|
|---:|---:|---:|---:|
|4|24.902|59.307|42.563|
|8|21.592|38.129|25.912|
|16|16.752|33.782|21.849|
|32|16.172|20.937|21.023|
|64|16.072|14.541|21.066|

实际生成 tokens：nano 64；KT 64；MoE-SpAc 67–73。保留原生EOS及投机解码尾轮。

[烟测汇总CSV](smoke_summary.csv) · [烟测逐请求CSV](smoke_per_request.csv) · [烟测审计](metadata/smoke_audit.json)

