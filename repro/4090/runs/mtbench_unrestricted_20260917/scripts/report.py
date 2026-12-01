import csv,statistics
from common import *
PREVIOUS=HOME/'mtbench_hbm_budget_20260915'
rows=[];groups=[]
for system in ['CACHED','MoE-SpAc']:
    d=ROOT/'main'/system
    batch=[json.loads(p.read_text()) for p in sorted(d.glob('*/result.json'))]
    rows+=batch
    if not batch:continue
    mem=d/'gpu_memory_summary.json'
    peak=json.loads(mem.read_text())['peak_bytes'] if mem.exists() else None
    groups.append(dict(system=system,memory_policy='unrestricted_single_gpu',n=len(batch),
        request_mean_tpot_ms=statistics.mean(r['tpot_ms'] for r in batch if r['tpot_ms'] is not None),
        valid_tpot_requests=sum(r['tpot_ms'] is not None for r in batch),expert_cache_slots=batch[0]['expert_cache_slots'],
        expert_cache_ratio=batch[0]['expert_cache_ratio'],expert_cache_gib=batch[0]['expert_cache_bytes']/2**30,
        actual_peak_gib=peak/2**30 if peak is not None else None,actual_kv_blocks=batch[0].get('kv_blocks'),
        min_output_tokens=min(r['generated_tokens'] for r in batch),max_output_tokens=max(r['generated_tokens'] for r in batch),
        over_output_budget_requests=sum(r['generated_tokens']>512 for r in batch),
        post_eos_continuation_requests=sum(r.get('post_eos_tokens',0)>0 for r in batch) if system=='CACHED' else None))
write(ROOT/'results.json',rows);write(ROOT/'summary.json',groups)
for name,data in [('summary.csv',groups),('per_request.csv',rows)]:
    if not data:continue
    fields=list(dict.fromkeys(k for r in data for k in r))
    with (ROOT/name).open('w') as f:w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(data)
old=json.loads((PREVIOUS/'summary.json').read_text());baseline=next(g for g in old if g['system']=='KTransformers')
comparison=[dict(system=g['system'],budget_label=str(g['hbm_budget_gib'])+' GiB' if g['hbm_budget_gib'] else 'native baseline',
    request_mean_tpot_ms=g['request_mean_tpot_ms'],expert_cache_ratio=g['expert_cache_ratio'],actual_peak_gib=g['actual_peak_gib'],source_run='20260915',new_measurement=False) for g in old]
comparison += [dict(system=g['system'],budget_label='unrestricted single GPU',request_mean_tpot_ms=g['request_mean_tpot_ms'],expert_cache_ratio=g['expert_cache_ratio'],actual_peak_gib=g['actual_peak_gib'],source_run='20260917',new_measurement=True) for g in groups]
with (ROOT/'comparison.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=list(comparison[0]));w.writeheader();w.writerows(comparison)
lines=['# MT-Bench 不设人为显存预算的补充实验','',f'已记录 {len(rows)}/160 条新正式结果。','',
    '仅补跑 CACHED 和 MoE-SpAc，每套系统 80 条请求、每个请求一次。KTransformers 按用户要求不补跑，沿用 2026-09-15 原生基线。',
    '保持同一张 GPU 1（RTX 4090，NVML 总显存 24564 MiB），取消 12/15/18/21 GiB 档位及配对显存目标；按物理显存和实测开销计算可容纳的 expert cache，并保留 256 MiB 运行余量。不是多卡实验，也不表示 54 GiB 的全部专家权重能放入单卡。',
    '沿用上一轮全部 80 条首轮 MT-Bench 原始 User:/Assistant: 提示、顺序、greedy、seed=20260719、原生 EOS、512-token 输出预算、1024-token 上下文及 CPU affinity 32–63 / 16 expert threads。',
    '主指标为逐请求原生 TPOT 的算术平均。CACHED 计时为 native step wall decode/(N−1)；MoE-SpAc 为 native decode interval/N，计时与停止语义不完全一致。',
    'CACHED 保留 direct-active=all、staging=0；限制 KV 的无用扩张以将剩余显存用于 expert cache，实际块数记录在结果中。MoE-SpAc 复用上一轮容量可配置的独立构建，不再修改引擎源码，仅改变独立 GGUF 的缓存容量。',
    'ratio = 实际缓存总槽位数 / 6144。显存峰值为 NVML 每 0.5 秒采样，包含加载和 warmup；采样不能保证捕捉所有瞬时尖峰。',
    '保留各自的引擎生命周期、EOS、超预算尾部及目标精度差异；CACHED 为 BF16，MoE-SpAc 为 F16/F32 target + Q8_0 drafter。','',
    '| 系统 | 新完成请求 | 平均 TPOT ms/token | 实际 cache ratio | cache 槽位 | 峰值 GiB |','|---|---:|---:|---:|---:|---:|']
for g in groups:
    peak=f"{g['actual_peak_gib']:.3f}" if g['actual_peak_gib'] is not None else '运行中'
    lines.append(f"| {g['system']} | {g['n']}/80 | {g['request_mean_tpot_ms']:.3f} | {g['expert_cache_ratio']*100:.5f}% | {g['expert_cache_slots']} | {peak} |")
lines+=['',f"KTransformers **复用旧基线，未补跑**：{baseline['request_mean_tpot_ms']:.3f} ms/token，峰值 {baseline['actual_peak_gib']:.3f} GiB，GPU expert cache ratio=0。",'',
    '与原四档对比见 comparison.csv；每次容量计算及验证保存在 calibration/；逐请求日志和输出位于 main/。']
(ROOT/'REPORT.md').write_text('\n'.join(lines)+'\n')
print('Reported',len(rows),'/160',flush=True)
