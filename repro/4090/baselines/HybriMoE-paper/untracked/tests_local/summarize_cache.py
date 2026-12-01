import csv,json,math
from pathlib import Path
ROOT=Path('/home/linke/benchmark_outputs/hybrimoe_paper_cache_20260910')
rows=[];details={}
for cache in [16,64]:
    r=ROOT/f'cache{cache}'
    data=[json.loads(x) for x in (r/'results.jsonl').read_text().splitlines() if x.strip()]
    assert len(data)==3
    probe=json.loads((r/'path_probe.json').read_text())
    mem=json.loads((r/'hbm_after_load.json').read_text())
    passed=all(x['ok'] and x['generated_tokens']>1 and math.isfinite(x['tpot_ms']) and x['tpot_ms']>0 for x in data)
    hits,misses=probe['fetch_hits'],probe['fetch_misses']
    details[cache]=dict(acceptance_passed=passed,quality_required=False,
        cache_hit_rate=hits/(hits+misses),hits=hits,misses=misses,
        hbm_after_load_gib=mem['device_used_bytes']/2**30,
        hbm_after_request_max_gib=max(x['hbm_device_used_bytes'] for x in data)/2**30,
        peak_torch_reserved_gib=max(x['hbm_peak_reserved_bytes'] for x in data)/2**30,
        cpu_assignments=probe['counts']['cpu_assignments'],gpu_assignments=probe['counts']['gpu_assignments'],
        mixed_schedules=probe['counts']['mixed_schedules'],
        mean_request_tpot_ms=sum(x['tpot_ms'] for x in data)/len(data),
        token_weighted_decode_tpot_ms=1000*sum(x['decode_seconds_after_first'] for x in data)/sum(x['generated_tokens']-1 for x in data))
    for x in data:rows.append(dict(cache_size=cache,dataset=x['dataset'],sample_id=x['sample_id'],generated_tokens=x['generated_tokens'],tpot_ms=x['tpot_ms'],ttft_ms=x['first_token_ms'],request_ok=x['ok'],output_quality_required=False))
with (ROOT/'comparison.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
(ROOT/'comparison.json').write_text(json.dumps(dict(rows=rows,cache_summary=details),indent=2)+'\n')
lines=['# HybriMoE-paper 单卡缓存对照\n',
'GPU2 RTX4090 24GB；CPU64–95、16计算线程；本地Q4_K_M GGUF + 原生Marlin W4；关闭CUDA Graph。使用仓库现有HSS和cache实现及上一轮已记录的最小兼容/索引修复，本轮没有修改调度算法。',
'\n每个配置运行MMLU-Pro validation、MT-Bench首轮、HumanEval各第一条，共3条请求。greedy、raw prompt、自然结束、最多512 tokens，prefetch_size=0。两组在GPU2先后运行，不同时争用GPU。',
'\n本次按照用户明确要求，**仅对hybrimoe-paper撤销输出质量门槛**；仍要求请求完成、生成至少2个token、TPOT有限且为正。原始输出保留，不将运行通过表述成答案正确。',
'\n| 数据集 | cache16 TPOT ms | cache64 TPOT ms | cache16 tokens | cache64 tokens |\n|---|---:|---:|---:|---:|']
for d in ['mmlu_pro','mt_bench','humaneval']:
    a=next(x for x in rows if x['cache_size']==16 and x['dataset']==d);b=next(x for x in rows if x['cache_size']==64 and x['dataset']==d)
    lines.append(f"| {d} | {a['tpot_ms']:.2f} | {b['tpot_ms']:.2f} | {a['generated_tokens']} | {b['generated_tokens']} |")
lines+=['\n| cache_size | 加载后设备显存 GiB | 请求后最大观测显存 GiB | GPU权重缓存命中率 | 运行验收 |\n|---|---:|---:|---:|---|']
for c,d in details.items():lines.append(f"| {c} | {d['hbm_after_load_gib']:.2f} | {d['hbm_after_request_max_gib']:.2f} | {d['cache_hit_rate']*100:.2f}% | {d['acceptance_passed']} |")
lines += ['\n显存设备占用来自cuda.mem_get_info的阶段性采样，不是连续采样的设备峰值；Torch推理期峰值reserved单独记录在comparison.json。',
'\n64是每层全部路由专家数，26个MoE层共1664个有效专家槽；配置数组还包含首个dense层，不能把该层当成MoE层。GPU中缓存的是Marlin量化权重，不是BF16的整模型。空余显存不意味着需要把cache_size设成大于64。',
'\n全缓存时仍保留原生HSS的CPU分配；GPU权重查询100%命中不等于全部专家计算都在GPU。prefetch_size=0时预取方法可能仍被调用，但不能解释成实际预取专家。',
'\n这是单次、小样本、自然输出长度不固定的对照，不能据此宣称统计显著的加速比。两组解码token序列可能不同；GPU0上同时段的外部任务状态也有变化，未控制整个主机负载。',
'\n推荐后续hybrimoe-paper使用cache_size=64，已覆盖全部路由专家；3请求烟测通过不保证更长上下文或全量数据集不OOM。原有约25ms CPU-only/CUDA Graph基准与此路径精度及计时不同，单独保留。',
'\n复现：`bash /home/linke/HybriMoE-paper/tests_local/run_cache_bench.sh 64 <新输出目录>`。CSV/JSON与两组完整输出均在本目录。']
(ROOT/'REPORT.md').write_text('\n'.join(lines)+'\n')
print(json.dumps(details,indent=2))
