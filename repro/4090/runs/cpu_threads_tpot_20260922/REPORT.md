# CPU 线程数与 TPOT 对比

已完成 30/30 组、2400/2400 条正式请求。结构审计问题：0。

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

## 正式实验结果与协议

两个模型，MT-Bench首轮80条，每组合一次，batch=1，输出预算512，保留原生EOS及投机尾轮。GPU1 RTX4090串行；原生计算线程4/8/16/32/64，无外层绑核和绑核拦截库。

固定容量：nano Qwen2016/DeepSeek1092槽位；MoE-SpAc复用Qwen B24的1106槽位及DeepSeek256槽位；KT为BF16 CPU experts。没有重新校准或调整容量。

沿用各框架历史生成协议：nano原User:/Assistant: formatter、context8192、temperature/top-k/top-p=.8/40/.95、seed20260719+索引；KT为Qwen chat/DeepSeek raw、context4096、.6/20/.95、seed123；MoE-SpAc为原文+escape、context4096、.8/40/.95/min-p .05、seed8、draft8及原GPU drafter。

主指标为有效请求原生TPOT算术平均：nano decode/(N−1)；KT graph replay稳定态（无replay则明确标注including-capture回退，含capture指标另存）；MoE-SpAc decode/N。KT原生逐步计时不含步后采样，nano和SpAc包含各自生成循环开销。各框架的输入、精度、计时和停止语义有差异。

各组仅一次，不估计重复测量误差、不声称统计显著；P95描述请求间分布。动态K正常依赖当前线程数的在线计时及自动校准，跨线程输出和实际工作量不保证相同。

|模型|框架|线程|有效/记录|平均 TPOT ms|中位数|P95|平均输出|峰值 GiB|相对16线程加速|
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
|deepseek|KTransformers sosp25-ae|4|80/80|59.733|59.695|60.579|415.2|3.229|0.562|
|deepseek|KTransformers sosp25-ae|8|80/80|37.808|37.767|38.197|415.2|3.229|0.887|
|deepseek|KTransformers sosp25-ae|16|80/80|33.544|33.531|33.694|415.2|3.229|1.000|
|deepseek|KTransformers sosp25-ae|32|80/80|21.157|21.133|21.335|415.2|3.229|1.585|
|deepseek|KTransformers sosp25-ae|64|80/80|14.747|14.766|14.947|415.2|3.229|2.275|
|deepseek|nano-vllm-moe-dynamic-k-adaptive|4|80/80|19.816|20.383|22.970|504.4|23.813|0.848|
|deepseek|nano-vllm-moe-dynamic-k-adaptive|8|80/80|19.350|19.507|22.250|505.8|23.813|0.868|
|deepseek|nano-vllm-moe-dynamic-k-adaptive|16|80/80|16.799|17.056|18.625|508.7|23.813|1.000|
|deepseek|nano-vllm-moe-dynamic-k-adaptive|32|80/80|15.313|15.454|16.517|483.8|23.815|1.097|
|deepseek|nano-vllm-moe-dynamic-k-adaptive|64|80/80|14.630|14.654|15.847|492.0|23.813|1.148|
|deepseek|MoE-SpAc|4|80/80|33.019|32.815|40.583|446.3|18.332|0.744|
|deepseek|MoE-SpAc|8|80/80|26.269|25.903|31.639|446.2|18.332|0.935|
|deepseek|MoE-SpAc|16|80/80|24.562|24.154|29.182|443.1|18.332|1.000|
|deepseek|MoE-SpAc|32|80/80|18.079|18.032|21.016|446.9|18.332|1.359|
|deepseek|MoE-SpAc|64|80/80|18.013|17.829|21.094|446.0|18.332|1.364|
|qwen|KTransformers sosp25-ae|4|80/80|90.371|90.318|91.290|327.0|3.656|0.550|
|qwen|KTransformers sosp25-ae|8|80/80|58.600|58.506|59.182|327.0|3.656|0.848|
|qwen|KTransformers sosp25-ae|16|80/80|49.718|49.716|50.014|327.0|3.656|1.000|
|qwen|KTransformers sosp25-ae|32|80/80|33.646|33.641|33.996|327.0|3.645|1.478|
|qwen|KTransformers sosp25-ae|64|80/80|25.219|25.220|25.510|327.0|3.649|1.971|
|qwen|nano-vllm-moe-dynamic-k-adaptive|4|80/80|27.823|27.685|33.099|511.1|23.422|0.829|
|qwen|nano-vllm-moe-dynamic-k-adaptive|8|80/80|25.865|25.215|30.273|511.0|23.422|0.892|
|qwen|nano-vllm-moe-dynamic-k-adaptive|16|80/80|23.061|22.955|25.591|512.0|23.422|1.000|
|qwen|nano-vllm-moe-dynamic-k-adaptive|32|80/80|21.779|21.593|23.457|511.4|23.422|1.059|
|qwen|nano-vllm-moe-dynamic-k-adaptive|64|80/80|21.429|21.419|22.904|508.4|23.422|1.076|
|qwen|MoE-SpAc|4|80/80|49.880|49.737|63.382|513.3|19.114|0.753|
|qwen|MoE-SpAc|8|80/80|41.170|41.494|50.923|513.4|19.114|0.913|
|qwen|MoE-SpAc|16|80/80|37.575|38.313|47.303|513.2|19.114|1.000|
|qwen|MoE-SpAc|32|80/80|37.738|37.615|45.682|511.9|19.114|0.996|
|qwen|MoE-SpAc|64|80/80|38.987|38.762|49.052|515.9|19.114|0.964|

![qwen](qwen_tpot_threads.png)

![deepseek](deepseek_tpot_threads.png)

显存为NVML每0.5秒采样，覆盖加载、预热和推理，可能漏掉更短的瞬态。辅助线程不计入N个专家/计算线程；实际线程、核心分布及OpenMP烟测证据保存在各组目录。

[汇总CSV](summary.csv) · [逐请求CSV](per_request.csv) · [审计](audit.json)
