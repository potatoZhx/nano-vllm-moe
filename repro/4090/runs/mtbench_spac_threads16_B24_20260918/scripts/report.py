import csv,statistics
from common import *
OLD=HOME/'mtbench_legacy_config_budget_20260917/main/MoE-SpAc/B24';NEW=ROOT/'main/MoE-SpAc/B24'
extra=['-t','16','-tb','16','-td','16','-tbd','16'];issues=[];pairs=[];groups=[]
requests=json.loads((ROOT/'metadata/requests_spac.json').read_text());assert len(requests)==80
for req in requests:
 id=req['request_id'];od=OLD/id;nd=NEW/id
 old=json.loads((od/'result.json').read_text());new=json.loads((nd/'result.json').read_text())
 oc=json.loads((od/'command.json').read_text());nc=json.loads((nd/'command.json').read_text())
 if nc!=oc+extra:issues.append(f'{id}: command changed beyond native threads')
 if json.loads((nd/'prompt_token_ids.json').read_text())!=json.loads((od/'prompt_token_ids.json').read_text()) or json.loads((nd/'prompt_token_ids.json').read_text())!=req['prompt_token_ids']:issues.append(f'{id}: tokens changed')
 if new['status']!='ok' or new['expert_cache_slots']!=1106 or new['seed']!=8:issues.append(f'{id}: runtime parameters')
 if abs(new['tpot_ms']-new['decode_time_ms']/new['decode_token_count'])>1e-5:issues.append(f'{id}: TPOT arithmetic')
 on=json.loads((od/'native.json').read_text());nn=json.loads((nd/'native.json').read_text())
 pairs.append(dict(request_id=id,old_tpot_ms=old['tpot_ms'],new_tpot_ms=new['tpot_ms'],delta_ms=new['tpot_ms']-old['tpot_ms'],reduction_percent=100*(1-new['tpot_ms']/old['tpot_ms']),old_tokens=old['generated_tokens'],new_tokens=new['generated_tokens'],old_accept_percent=on['accept_percent'],new_accept_percent=nn['accept_percent'],output_text_identical=(od/'output.txt').read_bytes()==(nd/'output.txt').read_bytes()))
for label,d in [('native_auto_128_baseline',OLD),('explicit_native_16',NEW)]:
 rows=[json.loads((d/r['request_id']/'result.json').read_text()) for r in requests];native=[json.loads((d/r['request_id']/'native.json').read_text()) for r in requests]
 peak=json.loads((d/'gpu_memory_summary.json').read_text())['peak_bytes']
 groups.append(dict(configuration=label,n=len(rows),request_mean_tpot_ms=statistics.mean(x['tpot_ms'] for x in rows),request_median_tpot_ms=statistics.median(x['tpot_ms'] for x in rows),expert_cache_slots=1106,expert_cache_ratio=1106/6144,actual_peak_gib=peak/2**30,output_tokens_mean=statistics.mean(x['generated_tokens'] for x in rows),native_accept_percent_mean=statistics.mean(x['accept_percent'] for x in native)))
 if peak>25757220864:issues.append(f'{label}: physical memory exceeded')
for name,repo in [('MoE-SpAc',REPOS['MoE-SpAc']),('MoE-SpAc-original',HOME/'MoE-SpAc')]:
 for p,h in json.loads((ROOT/'metadata'/f'{name}_source_hashes.json').read_text()).items():
  if not (repo/p).exists() or file_hash(repo/p)!=h:issues.append(f'Source changed {name}/{p}')
info=json.loads((ROOT/'metadata/spac_binary_hash.json').read_text())
if file_hash(info['path'])!=info['sha256']:issues.append('Binary changed')
if len(list(NEW.glob('*/result.json')))!=80:issues.append('Result count not 80')
write(ROOT/'audit.json',dict(expected=80,recorded=len(pairs),complete=not issues,integrity_issues=issues,command_difference_only_native_thread_flags=True if not issues else None))
write(ROOT/'summary.json',groups);write(ROOT/'paired_results.json',pairs)
for name,rows in [('summary.csv',groups),('paired_results.csv',pairs)]:
 with (ROOT/name).open('w') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
o,n=groups;reduction=100*(1-n['request_mean_tpot_ms']/o['request_mean_tpot_ms'])
stats=dict(mean_tpot_reduction_percent=reduction,speedup=o['request_mean_tpot_ms']/n['request_mean_tpot_ms'],faster_requests=sum(r['new_tpot_ms']<r['old_tpot_ms'] for r in pairs),identical_output_requests=sum(r['output_text_identical'] for r in pairs))
write(ROOT/'comparison.json',stats)
lines=['# MoE-SpAc 24 GiB 原生16线程对照实验','',
'80条MT-Bench首轮请求各跑一次；对照基线为2026-09-17的自动线程运行，本轮仅新增显式16线程运行。CACHED、KTransformers及其他显存档位未重跑。',
'启动命令逐请求验证：唯一变化为增加 -t 16 -tb 16 -td 16 -tbd 16。模型文件、二进制、1106缓存槽位、输入、seed=8、temperature=0.8、top-k=40、top-p=0.95、min-p=0.05、原生采样顺序、context=4096、draft=8、原生停止和512-token预算均保留。',
'GPU1，CPU affinity32–63，OMP/MKL/OPENBLAS/NUMEXPR线程环境变量均16。使用同一构建的参数探针验证四组原生参数均16，显式OpenMP团队大小16；历史自动配置探针重现为128。',
'两组均为逐请求原生 decode_seconds/decoded_tokens 的算术平均。GPU峰值按NVML每0.5秒采样，包含加载和warmup。', '',
'| 配置 | 请求数 | 平均 TPOT ms/token | 峰值 GiB | 平均输出tokens | 平均接受率 |','|---|---:|---:|---:|---:|---:|']
for g in groups:lines.append(f"| {g['configuration']} | {g['n']} | {g['request_mean_tpot_ms']:.3f} | {g['actual_peak_gib']:.3f} | {g['output_tokens_mean']:.3f} | {g['native_accept_percent_mean']:.3f}% |")
lines+=['',f"请求平均TPOT降低 **{reduction:.2f}%**，速度比 **{stats['speedup']:.3f}×**；{stats['faster_requests']}/80条请求TPOT降低；{stats['identical_output_requests']}/80条输出文本完全一致。",'',
'这是与历史基线的单次对照，未用重复试验估计时间波动；原生线程数可能影响浮点运算顺序及随机采样输出，逐请求输出长度与接受率另行记录。', '',f"完整性检查：{len(issues)}个问题。逐请求对比见paired_results.csv，参数探针见metadata/thread_parameter_probe.json。"]
(ROOT/'REPORT.md').write_text('\n'.join(lines)+'\n');print('Report/audit:',len(pairs),'requests,',len(issues),'issues',stats,flush=True)
if issues:raise SystemExit(1)
