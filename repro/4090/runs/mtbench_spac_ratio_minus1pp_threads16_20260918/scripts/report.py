import csv,statistics
from common import *
PREVIOUS=HOME/'mtbench_legacy_config_budget_20260917';CONTROL=HOME/'mtbench_spac_threads16_B24_20260918'
rows=[];groups=[]
for b in BUDGETS:
 d=ROOT/'main/MoE-SpAc'/f'B{b}'
 batch=[json.loads(p.read_text()) for p in sorted(d.glob('*/result.json'))]
 if not batch:continue
 for row in batch:
  nr=json.loads((d/row['request_id']/'native.json').read_text());row['native_accept_percent']=nr['accept_percent'];row['native_threads']=16
 rows+=batch
 peak=json.loads((d/'gpu_memory_summary.json').read_text())['peak_bytes'] if (d/'gpu_memory_summary.json').exists() else None
 groups.append(dict(system='MoE-SpAc',hbm_budget_gib=b,n=len(batch),request_mean_tpot_ms=statistics.mean(r['tpot_ms'] for r in batch),expert_cache_slots=batch[0]['expert_cache_slots'],expert_cache_ratio=batch[0]['expert_cache_ratio'],actual_peak_gib=peak/2**30 if peak else None,native_threads=16,output_tokens_mean=statistics.mean(r['generated_tokens'] for r in batch),native_accept_percent_mean=statistics.mean(r['native_accept_percent'] for r in batch),max_output_tokens=max(r['generated_tokens'] for r in batch),over_output_budget_requests=sum(r['generated_tokens']>512 for r in batch)))
write(ROOT/'results.json',rows);write(ROOT/'summary.json',groups)
for name,data in [('summary.csv',groups),('per_request.csv',rows)]:
 if data:
  with (ROOT/name).open('w') as f:w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in data for k in r)));w.writeheader();w.writerows(data)
old=json.loads((PREVIOUS/'summary.json').read_text());fixed=json.loads((CONTROL/'summary.json').read_text())[-1]
comparison=[]
for g in groups:
 auto=next(r for r in old if r['system']=='MoE-SpAc' and r['hbm_budget_gib']==g['hbm_budget_gib'])
 cached=next(r for r in old if r['system']=='CACHED' and r['hbm_budget_gib']==g['hbm_budget_gib'])
 comparison.append(dict(budget_gib=g['hbm_budget_gib'],new_tpot_ms=g['request_mean_tpot_ms'],new_ratio=g['expert_cache_ratio'],new_peak_gib=g['actual_peak_gib'],legacy_auto_threads_tpot_ms=auto['request_mean_tpot_ms'],legacy_ratio=auto['expert_cache_ratio'],cached_reused_tpot_ms=cached['request_mean_tpot_ms'],cached_reused_ratio=cached['expert_cache_ratio'],cached_reused_peak_gib=cached['actual_peak_gib']))
if comparison:
 with (ROOT/'comparison.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=list(comparison[0]));w.writeheader();w.writerows(comparison)
lines=['# MoE-SpAc 五档缓存比例降低1个百分点，原生16线程重跑','',f'已完成 {len(rows)}/400 条正式结果。每档80条MT-Bench首轮请求、每请求一次；校准不计入正式均值。','',
'本次仅运行MoE-SpAc。相对2026-09-17五档实际ratio，以每档减1个百分点为目标并取整，12 GiB经原生容量限制修正后，最终槽位为128、351、582、813、1045。15–24 GiB档实际减少61槽位，即0.99283854个百分点；12 GiB原候选120槽位触发原生索引断言，采用128槽位下限，实际减少53槽位，即0.86263021个百分点。原结果和失败日志均保留。',
'所有档位显式 -t 16 -tb 16 -td 16 -tbd 16，并使用同一构建参数探针验证四组16及OpenMP团队16。GPU1，CPU affinity32–63，OMP/MKL/OPENBLAS/NUMEXPR环境变量16。',
'沿用已验证的2026-09-18 B24线程对照设置：题目原文+escape、seed=8、context=4096、draft=8、temperature=0.8/top-k=40/top-p=0.95/min-p=0.05及原生采样顺序，原生EOS和512-token预算处理。',
'不修改引擎源码；复用原二进制，仅独立GGUF缓存容量发生变化，非缓存tensor完整字节比较一致。每请求单独原生进程和warmup。',
'主指标为逐请求native decode_seconds/decoded_tokens算术平均。NVML显存每0.5秒采样，包含加载与warmup，不保证捕捉瞬时尖峰。标称预算不等于实际显存。','',
'| 预算 GiB | 完成 | 缓存槽位 | 实际ratio | 平均TPOT ms/token | 峰值 GiB | 平均接受率 |','|---|---:|---:|---:|---:|---:|---:|']
for g in groups:
 peak=f"{g['actual_peak_gib']:.3f}" if g['actual_peak_gib'] else '运行中'
 lines.append(f"| {g['hbm_budget_gib']} | {g['n']}/80 | {g['expert_cache_slots']} | {g['expert_cache_ratio']*100:.5f}% | {g['request_mean_tpot_ms']:.3f} | {peak} | {g['native_accept_percent_mean']:.3f}% |")
lines+=['','## 对照说明','',
'comparison.csv包含旧CACHED结果和旧MoE-SpAc自动线程结果；后者同时改变了线程数与缓存比例，不能把差异仅归因于减少缓存。',
f"同为显式16线程的24 GiB参考点：1106槽位、18.0013%、TPOT {fixed['request_mean_tpot_ms']:.3f} ms/token。"]
if any(g['hbm_budget_gib']==24 for g in groups):
 g=next(g for g in groups if g['hbm_budget_gib']==24)
 lines+=['',f"本轮24 GiB为1045槽位、17.0085%、TPOT {g['request_mean_tpot_ms']:.3f} ms/token，相比上述16线程参考点变化 {(g['request_mean_tpot_ms']/fixed['request_mean_tpot_ms']-1)*100:+.2f}%。均为单次测量，未估计重复运行波动。"]
lines += ['', '## 非单调结果与限制', '', '21、24 GiB档分别有77/80条请求慢于18 GiB档；各连续20条请求分组的均值也均更高，因此并非由个别慢请求拉高。四项原生线程参数、逐请求命令、提示词及容量均通过校验。当前记录不足以将这一变化确定归因于缓存实现、主机负载或运行波动；保留单次结果，不进行额外重复实验。逐请求分布见performance_distribution.json。', '保留原生停止行为：512是传给引擎的输出预算，原生投机解码可能越过该值；本轮最大521 tokens，未人工截断。']
(ROOT/'REPORT.md').write_text('\n'.join(lines)+'\n');print('Reported',len(rows),'/400',flush=True)
