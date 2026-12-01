# Qwen 固定 K=1 补充实验与合并结果

K=1完成 5/5 组、200/200 条正式请求；合并旧K=2/3/4/6/8结果，共 30/30 组。

模型Qwen3-30B-A3B，CACHED。严格复用2026-09-18固定K实验配置，仅max_draft_tokens从2改为1。使用独立源码副本，165个源码/配置文件及reroute、slot-profile资源哈希与旧实验一致。原共享仓库后续已有变更，因此没有用新源码替代原配置对应实现。
原GPU1、CPU affinity32–63、CPU expert后端16线程；temperature=0.8、top-k=40、top-p=0.95、原生EOS、512-token输出预算、8192上下文、25块KV。direct-active=all、staging=0、CPU expert enabled；draft_stop_policy=none、acceptance_predictor_enabled=False、draft_tpot_stop_rule=first_increase、route-cost mode=shadow，verify graph buckets 2–10。每档独立引擎，预热不计入正式均值。
MT-Bench原顺序前40条(ID81–120)，writing、roleplay、reasoning、math子集，seed=20260719+source_index。每组只测一次，旧固定K和动态K均复用，不报告统计显著性或完整MT-Bench结论。

|预算 GiB|K=1|K=2|K=3|K=4|K=6|K=8|旧动态K|最优固定K|
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|12|44.153|47.852|51.787|56.086|64.782|75.726|46.791|1|
|15|35.014|36.018|38.156|41.353|45.354|50.534|35.978|1|
|18|29.259|29.027|29.674|31.571|33.325|35.845|29.795|2|
|21|25.946|25.188|24.602|25.792|27.567|28.490|25.592|3|
|24|23.247|22.494|22.380|22.754|23.220|23.970|22.935|3|

TPOT单位ms/token，主指标为逐请求decode/(N−1)的算术均值，越低越好。

|预算 GiB|K=1槽位|缓存比例|K=1峰值GiB|
|---:|---:|---:|---:|
|12|576|9.37500%|11.133|
|15|912|14.84375%|14.073|
|18|1296|21.09375%|17.615|
|21|1632|26.56250%|20.573|
|24|2016|32.81250%|23.922|

已复核55,338轮draft，99轮尾部缩短全部符合剩余预算；逐请求提示词、顺序、种子、采样参数、配置差异、缓存分配、25块KV和TPOT算术校验通过。显存NVML每0.5秒采样，含加载和预热，可能漏掉瞬时尖峰。

[合并对照表CSV](combined_tpot_table.csv) · [合并汇总CSV](combined_summary.csv) · [新增逐请求CSV](per_request.csv) · [补充校验](supplement_audit.json) · [合并曲线图](combined_tpot_by_budget.png)
