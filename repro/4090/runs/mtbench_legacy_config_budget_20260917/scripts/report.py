import csv,statistics
from common import *
rows=[];groups=[]
for system in ['CACHED','MoE-SpAc']:
 for budget in BUDGETS:
    d=ROOT/'main'/system/f'B{budget}'
    batch=[json.loads(p.read_text()) for p in sorted(d.glob('*/result.json'))]
    if not batch:continue
    for row in batch:
        if system=='CACHED':
            prof=json.loads((d/row['request_id']/'profile.json').read_text())
            drafted=prof.get('spec_draft_tokens_total',0);accepted=prof.get('spec_accepted_tokens_total',0)
            row['native_drafted_tokens']=drafted;row['native_accepted_tokens']=accepted
            row['native_accept_percent']=100*accepted/drafted if drafted else None
        else:
            nr=json.loads((d/row['request_id']/'native.json').read_text())
            row['native_drafted_tokens']=nr.get('n_drafted');row['native_accepted_tokens']=nr.get('n_accept');row['native_accept_percent']=nr.get('accept_percent')
    rows+=batch
    peak=json.loads((d/'gpu_memory_summary.json').read_text())['peak_bytes'] if (d/'gpu_memory_summary.json').exists() else None
    valid=[r['tpot_ms'] for r in batch if r['tpot_ms'] is not None]
    native=[json.loads((d/r['request_id']/'native.json').read_text()) for r in batch]
    groups.append(dict(system=system,hbm_budget_gib=budget,n=len(batch),valid_tpot_requests=len(valid),request_mean_tpot_ms=statistics.mean(valid) if valid else None,
        expert_cache_slots=batch[0]['expert_cache_slots'],expert_cache_ratio=batch[0]['expert_cache_ratio'],expert_cache_gib=batch[0]['expert_cache_bytes']/2**30,
        actual_peak_gib=peak/2**30 if peak else None,actual_kv_blocks=batch[0].get('kv_blocks'),
        output_tokens_mean=statistics.mean(r['generated_tokens'] for r in batch),min_output_tokens=min(r['generated_tokens'] for r in batch),max_output_tokens=max(r['generated_tokens'] for r in batch),
        over_output_budget_requests=sum(r['generated_tokens']>512 for r in batch),post_eos_continuation_requests=sum(r.get('post_eos_tokens',0)>0 for r in batch) if system=='CACHED' else None,
        native_accept_percent_mean=statistics.mean(r['native_accept_percent'] for r in batch if r['native_accept_percent'] is not None)))
write(ROOT/'results.json',rows);write(ROOT/'summary.json',groups)
for name,data in [('summary.csv',groups),('per_request.csv',rows)]:
 if data:
    fields=list(dict.fromkeys(k for r in data for k in r))
    with (ROOT/name).open('w') as f:w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(data)
with (ROOT/'metadata/kt_reused_summary.csv').open() as f:kt=next(r for r in csv.DictReader(f) if r['dataset']=='mt_bench')
lines=['# MT-Bench 旧工作负载配置与五档缓存容量实验','',f'已记录 {len(rows)}/800 条正式结果。','',
'每个系统每档80条首轮请求，单次运行；KTransformers 未重跑，复用2026-09-16旧三数据集MT-Bench基线。',
'CACHED 使用冻结的最新 auto 算法，direct-active=all、staging=0；User:/Assistant: 提示词，temperature=0.8、top-k=40、top-p=0.95，seed=20260719+原始索引，max_model_len=8192、25个KV blocks。',
'MoE-SpAc 使用旧题目原文、escape、seed=8、context=4096、draft=8及原生线程参数；原生temperature=0.8、top-k=40、top-p=0.95、min-p=0.05。两引擎min-p支持和采样顺序不同，未声称完全统一采样。',
'两者均保留原生EOS判断和512-token预算处理；没有修改引擎停止或采样源码。CACHED保留原生可能的轮内EOS后续写，MoE-SpAc保留输出预算尾部。',
'主指标是逐请求原生TPOT的算术平均；CACHED为decode/(N−1)，MoE-SpAc为decode/N。N≤1且无有效TPOT时单独记录，不记成0。',
'24 GiB基准：CACHED 2016槽位（32.8125%），MoE-SpAc 1106槽位（18.0013%）；其他档按扣除实测固定开销和256 MiB余量后的预算比例缩放。ratio分母6144，每expert 9 MiB。',
'两系统的相同档位是相同预算上限，并不要求实际显存相等。GPU1 NVML每0.5秒采样，峰值包含加载和warmup；不能保证捕获所有瞬时尖峰。',
'单GPU串行；CPU affinity 32–63，线程环境16。CACHED每档复用引擎，MoE-SpAc每请求独立原生进程。CACHED BF16，MoE-SpAc原目标F16/F32和Q8_0 drafter。',
'相对旧三数据集，主动改变了CACHED算法、共同采样参数及停止设置，MoE-SpAc容量基准改为18%；此系列并非原三数据集的逐项复刻。','',
'| 系统 | 预算 GiB | 完成请求 | 平均 TPOT ms/token | 实际 ratio | 槽位 | 峰值 GiB |','|---|---:|---:|---:|---:|---:|---:|']
for g in groups:
 peak=f"{g['actual_peak_gib']:.3f}" if g['actual_peak_gib'] else '运行中'
 lines.append(f"| {g['system']} | {g['hbm_budget_gib']} | {g['n']}/80 | {g['request_mean_tpot_ms']:.3f} | {g['expert_cache_ratio']*100:.5f}% | {g['expert_cache_slots']} | {peak} |")
lines+=['',f"KTransformers旧原生基线（未重跑）：**{float(kt['decode_tpot_ms_mean']):.3f} ms/token**，原chat/sampling配置，详见metadata/kt_reused_run_config.json。",'',
'配置冻结、容量推算与校准位于metadata/和calibration/；逐请求输出、原生日志及计时位于main/。']
(ROOT/'REPORT.md').write_text('\n'.join(lines)+'\n');print('Reported',len(rows),'/800',flush=True)
