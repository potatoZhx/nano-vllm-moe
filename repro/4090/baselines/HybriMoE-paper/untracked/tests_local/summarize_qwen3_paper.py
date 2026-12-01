import csv,json,math
from pathlib import Path
r=Path('/home/linke/benchmark_outputs/hybrimoe_paper_qwen3_20260910')
run=r/'cache48_expandable'
rows=[json.loads(x) for x in (run/'results.jsonl').read_text().splitlines() if x.strip()]
assert len(rows)==3 and all(x['ok'] and x['generated_tokens']>1 and math.isfinite(x['tpot_ms']) and x['tpot_ms']>0 for x in rows)
probe=json.loads((run/'path_probe.json').read_text())
assert probe['counts']['cpu_assignments']>0 and probe['counts']['gpu_assignments']>0
assert probe['counts']['routing_position_mismatches']==0
mem=json.loads((run/'hbm_after_load.json').read_text())
metrics=[{k:x[k] for k in ['dataset','sample_id','generated_tokens','tpot_ms','first_token_ms','hbm_peak_allocated_bytes','hbm_peak_reserved_bytes','hbm_device_used_bytes']} for x in rows]
with (r/'summary.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=list(metrics[0]));w.writeheader();w.writerows(metrics)
d=dict(acceptance_passed=True,output_quality_required=False,model='Qwen3-30B-A3B',cache_size=48,cache_ratio=.375,prefetch_size=0,rows=metrics,
       hbm_after_load_gib=mem['device_used_bytes']/2**30,hbm_observed_after_request_max_gib=max(x['hbm_device_used_bytes'] for x in rows)/2**30,
       hbm_peak_torch_reserved_gib=max(x['hbm_peak_reserved_bytes'] for x in rows)/2**30,path_probe=probe,full_suite_launched=False)
(r/'summary.json').write_text(json.dumps(d,indent=2)+'\n')
lines=['# Qwen3-30B-A3B HybriMoE-paper 适配与测试\n',
'结论：单卡48专家缓存配置完成三个数据集各一条请求，CPU/GPU混合调度路径经计数确认。按照用户授权，只验收运行和计时，不以输出质量为门槛。本次没有运行三数据集全量。',
'\n## 配置\n',
'- 单GPU2 RTX4090，CPU64–95，16计算线程。48层、每层128专家、top8；缓存每层48，即37.5%，共2304个槽位。',
'- GPU专家为原生Marlin W4；本地Qwen GGUF专家为F16，CPU仍使用这些F16权重及BF16输入输出。不能将整个执行路径称为统一4bit或统一BF16。',
'- chat template、thinking关闭、greedy、自然结束且最多512 tokens；MMLU-Pro validation、MT-Bench首轮、HumanEval各第一条；CUDA Graph关闭。',
'- prefetch_size=0遵循作者README示例；支持通过CLI改变该值，但本轮未验证启用预取的Qwen运行结果。HSS固定成本系数、prefill全GPU及下一层评分预取均沿用仓库实现，未重写成论文另一种算法。',
'- PYTORCH_ALLOC_CONF=expandable_segments:True；加载后empty_cache仅释放未用临时显存块，不卸载活跃专家。',
'\n## 实测\n\n| 数据集 | 输出tokens | TPOT ms/token | TTFT ms |\n|---|---:|---:|---:|']
for x in rows:lines.append(f"| {x['dataset']} | {x['generated_tokens']} | {x['tpot_ms']:.2f} | {x['first_token_ms']:.2f} |")
lines += [f"\n加载后设备显存 {d['hbm_after_load_gib']:.2f} GiB；请求结束时最大观测设备占用 {d['hbm_observed_after_request_max_gib']:.2f} GiB。设备值是阶段采样，Torch推理期reserved峰值另见summary.json。",f"\n调用计数：{json.dumps(probe['counts'],ensure_ascii=False)}；GPU权重查询hit={probe['fetch_hits']}、miss={probe['fetch_misses']}。计数覆盖模型加载、prefill、decode等阶段，不是独立token数。prefetch=0时方法计数不代表实际预取量。",
'\n## 改动范围\n',
'- 新增 operators/qwen3_paper.py：保留Qwen3 top-k及归一化路由，将专家调用转接到原生KTransformersExperts/KExpertsMarlin；将路由分数接入原生KScoreAwareCache。',
'- 新增 optimize_rules/Qwen3-30B-A3B-Paper.yaml：沿用已有Qwen适配的线性层/模型配置，将CPU专家后端换成原生Marlin混合后端。',
'- models.py：复用原工作目录已有的Qwen3 RoPE与新版decoder返回值兼容改动，仅影响KQwen2MoeModel类。',
'- custom_gguf.py：增加Qwen3 q_norm/k_norm名称映射。',
'- 测试脚本为缓存构造提供n_routed_experts别名，使用Qwen3真实moe_intermediate_size=768，避免错误使用dense intermediate_size=6144。',
'- HSS、缓存替换、预取未新增算法修改；仍包含前一轮记录过的路由索引修复及DeepSeek加载兼容补丁。旧CPU-only baseline目录未改。',
'\n## 失败与容量选择\n',
'首次加载缺少Q/K norm权重名映射，补齐后cache16的128-token请求通过，TPOT约215.04ms。首次cache48加载出现OOM：活跃张量约19.56GiB、分配器保留未用约3.44GiB；采用expandable_segments后完成加载与测试。因此推荐配置必须带分配器设置。48不是已经证明的理论最大容量，而是本轮通过且为更长prompt留出余量的配置；完整128专家缓存没有测试。',
'\n## 入口\n',
'单卡三数据集首条：`bash /home/linke/HybriMoE-paper/tests_local/run_qwen3_paper.sh <新输出目录>`。',
'三数据集全量入口（默认validation70、MT80首轮、HumanEval164，当前未启动）：`python /home/linke/HybriMoE-paper/tests_local/run_qwen3_paper_suite.py --output-dir <新输出目录>`。可设置--cache-size及--prefetch-size。',
'\n三个数据集suite dry-run均通过，见suite_dry_run。原始输出、内存数据、调用计数与失败日志全部保留。少量请求不能替代全量稳定性验证；本次计时与此前约52ms的CPU-only/CUDA Graph Qwen基准口径不同，不能作为同实现加速比。']
(r/'REPORT.md').write_text('\n'.join(lines)+'\n')
print(json.dumps({k:v for k,v in d.items() if k not in ['path_probe']},indent=2))
